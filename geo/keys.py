"""Просторові ключі групування рядків: ділянка траси, відстань, зона, місцевість; тло — рівномірні точки в зоні.

Усі функції приймають 1-D масиви lon/lat (WGS84) і повертають масив, вирівняний з ними. Посилання ("of") тут не
розв'язуються: на вхід ідуть уже готові геометрії та район.
"""
from __future__ import annotations
import dataclasses
import math
import numpy as np
import shapely
from shapely.ops import substring
from . import ops
from .layers import raster
from .layers.cover import cover_class_name
from .layers.select import ASPECT_FLAT_PCT

KEYS = ("along", "dist", "zone", "terrain")
TERRAIN = ("elev", "slope", "aspect", "cover")
FLAT = "рівно"
_FIELDS = {"along": ("of", "step_m", "max_offset_m"), "dist": ("of", "bins_m"), "zone": ("of",), "terrain": ("of", "bins")}
_END_TOL_M = 1.0
MAX_BINS = 2000          # ділянок на лінію: більше не прочитати ні моделі, ні на карті
MAX_GRID_CELLS = 4_000_000   # клітин рамки тла: обмежує пам'ять для витягнутих косих зон


def parse(spec: dict) -> dict:
    """Перевіряє й нормалізує опис ключа. Посилання не розв'язує."""
    if not isinstance(spec, dict) or spec.get("key") not in KEYS:
        raise ValueError(f"невідомий ключ {spec.get('key') if isinstance(spec, dict) else spec!r}; доступні: {', '.join(KEYS)}")
    k = spec["key"]
    extra = set(spec) - {"key", *_FIELDS[k]}
    if extra:
        raise ValueError(f"ключ «{k}» не має полів {sorted(extra)}; доступні: {', '.join(_FIELDS[k])}")
    of = spec.get("of")
    if k == "zone":
        of = [of] if isinstance(of, str) else of
        if not of or not isinstance(of, list) or not all(isinstance(z, str) and z for z in of):
            raise ValueError("ключ «zone»: «of» — непорожній список посилань на зони")
        return {"key": k, "of": list(of)}
    if not isinstance(of, str) or not of:
        raise ValueError(f"ключ «{k}»: «of» — посилання на об'єкт або шар (рядок)")
    if k == "along":
        return {"key": k, "of": of, "step_m": _positive(spec, "step_m"), "max_offset_m": _positive(spec, "max_offset_m")}
    if k == "dist":
        return {"key": k, "of": of, "bins_m": _bins(spec.get("bins_m"), "bins_m")}
    if of not in TERRAIN:
        raise ValueError(f"ключ «terrain»: невідомий шар «{of}»; доступні: {', '.join(TERRAIN)}")
    if spec.get("bins") is not None and of not in ("elev", "slope"):
        raise ValueError("ключ «terrain»: «bins» можна задати лише для elev і slope")
    return {"key": k, "of": of, "bins": _bins(spec.get("bins"), "bins")}


def label(spec: dict) -> str:
    """Стала назва колонки результату."""
    s = parse(spec)
    if s["key"] == "along":
        return f"along:{s['of']}:{s['step_m']:g}"
    return "zone" if s["key"] == "zone" else f"{s['key']}:{s['of']}"


def along(line, lon, lat, step_m, max_offset_m) -> tuple[np.ndarray, dict]:
    """Початок ділянки (м від початку траси, кратний step_m) для кожної точки; NaN — точка поза коридором
    max_offset_m або за торцем траси."""
    if not max_offset_m or max_offset_m <= 0 or not step_m or step_m <= 0:
        raise ValueError("along: step_m і max_offset_m мають бути > 0")
    line = _line(line)
    to_m, _ = ops.local_proj(line)
    lm = to_m(line)
    length = lm.length
    pts = to_m(shapely.points(np.asarray(lon, float), np.asarray(lat, float)))
    s = shapely.line_locate_point(lm, pts)
    off = shapely.distance(lm, pts)
    xy = shapely.get_coordinates(pts, include_z=False) if len(pts) else np.empty((0, 2))
    c = shapely.get_coordinates(shapely.remove_repeated_points(lm))
    head = np.einsum("ij,j->i", xy - c[0], _unit(c[1] - c[0]))
    tail = np.einsum("ij,j->i", xy - c[-1], _unit(c[-1] - c[-2]))
    n = n_bins(length, step_m)
    out = np.minimum(np.floor(s / step_m), n - 1) * step_m
    bad = ~(off <= max_offset_m) | ((s <= 1e-6) & (head < -_END_TOL_M)) | ((s >= length - 1e-6) & (tail > _END_TOL_M))
    out[bad] = np.nan
    warnings = [] if lm.is_simple and not lm.is_ring else ["траса має петлю чи самоперетин: точку біля перетину віднесено до однієї з ділянок довільно"]
    return out, {"length_m": round(length, 1), "step_m": step_m, "max_offset_m": max_offset_m,
                 "n_bins": n,
                 "excluded": int(bad.sum()), "warnings": warnings}


def n_bins(length, step_m) -> int:
    n = max(1, math.ceil(length / step_m - 1e-9))
    if n > MAX_BINS:
        raise ValueError(f"крок {step_m:g} м дає {n} ділянок на {length:.0f} м — понад {MAX_BINS}; найменший крок ≈ {math.ceil(length / MAX_BINS)} м")
    return n


def bins(length, step_m) -> list[list[float]]:
    """[[початок, кінець], …] ділянок лінії довжини length; остання — неповна."""
    return [[i * step_m, min((i + 1) * step_m, round(length, 1))] for i in range(n_bins(length, step_m))]


def along_bins(line, step_m, max_offset_m) -> list[tuple[float, object]]:
    """[(початок ділянки, полігон коридору WGS84)] — відрізок ділянки з плоскими торцями, для малювання траси за ділянками."""
    line = _line(line)
    to_m, to_deg = ops.local_proj(line)
    lm = to_m(line)
    n = n_bins(lm.length, step_m)
    return [(i * step_m, to_deg(substring(lm, i * step_m, min((i + 1) * step_m, lm.length)).buffer(max_offset_m, cap_style="flat")))
            for i in range(n)]


def dist(geom, lon, lat, bins_m=None) -> np.ndarray:
    """Відстань, м, від кожної точки до geom (усередині полігону — 0); з bins_m — підписи «0–50», …, «>1000»."""
    to_m, _ = ops.local_proj(geom)
    d = shapely.distance(to_m(geom), to_m(shapely.points(np.asarray(lon, float), np.asarray(lat, float))))
    return _labels(d, bins_m, 0) if bins_m else d


def zone(named: dict, lon, lat) -> np.ndarray:
    """Назва першої (за порядком) зони, що містить точку; None — жодної."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = np.full(lon.shape, None, object)
    for name, g in reversed(list(named.items())):
        shapely.prepare(g)
        out[shapely.contains_xy(g, lon, lat)] = name
    return out


def terrain(region, what, lon, lat, bins=None) -> np.ndarray:
    """Значення шару місцевості в точках: elev — висота, м; slope — схил, %; aspect — сторона світу (ops.WINDS) або «рівно»;
    cover — назва класу покриву. Відсутній шар → LayerMissing."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if what not in TERRAIN:
        raise ValueError(f"невідомий шар «{what}»; доступні: {', '.join(TERRAIN)}")
    if what == "cover":
        return np.array([None if v != v else cover_class_name(v) for v in raster.sample(region, "cover", lon, lat)], object)
    if what == "elev" or not len(lon):
        v = raster.sample(region, "dem", lon, lat).astype(float)
    else:
        # одне вікно на всі точки: схил із сусідніх клітин, а не по точці
        # shortcut: одне вікно на всі точки; понад ~55×55 км растр проріджується і схил занижується — тоді читати плитками
        win = raster.read_geom(region, "dem", shapely.multipoints(np.column_stack([lon, lat])), pad_m=100)
        slope = dataclasses.replace(win, data=raster.slope_pct(win)).sample(lon, lat).astype(float)
        if what == "aspect":
            asp = dataclasses.replace(win, data=raster.aspect_deg(win)).sample(lon, lat)
            sector = np.floor((np.nan_to_num(asp) + 22.5) / 45).astype(int) % 8
            out = np.array([ops.WINDS[i] for i in sector], object)
            out[slope < ASPECT_FLAT_PCT] = FLAT
            out[np.isnan(slope) | np.isnan(asp)] = None
            return out
        v = slope
    return _labels(v, bins, 0 if what == "slope" else None) if bins else v


def background(zone_geom, step_m, max_points=200_000) -> tuple[np.ndarray, np.ndarray]:
    """Рівномірна сітка точок (крок step_m метрів) у полігоні зони → lon, lat."""
    if zone_geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("тло будується лише в полігоні зони")
    if not step_m or step_m <= 0:
        raise ValueError("крок тла має бути > 0")
    to_m, to_deg = ops.local_proj(zone_geom)
    zm = to_m(zone_geom)
    if zm.area / step_m ** 2 > max_points:
        raise ValueError(f"крок {step_m:g} м дає понад {max_points} точок; найменший допустимий крок ≈ {math.ceil(math.sqrt(zm.area / max_points))} м")
    x0, y0, x1, y1 = zm.bounds
    if ((x1 - x0) / step_m) * ((y1 - y0) / step_m) > MAX_GRID_CELLS:   # сітка будується на всю рамку зони
        raise ValueError(f"зона надто витягнута для кроку {step_m:g} м: рамка дає понад {MAX_GRID_CELLS} клітин — збільште крок")
    x, y = np.meshgrid(np.arange(x0 + step_m / 2, x1, step_m), np.arange(y0 + step_m / 2, y1, step_m))
    x, y = x.ravel(), y.ravel()
    shapely.prepare(zm)
    inside = shapely.contains_xy(zm, x, y)
    xy = shapely.get_coordinates(to_deg(shapely.points(x[inside], y[inside])))
    return (xy[:, 0], xy[:, 1]) if len(xy) else (np.empty(0), np.empty(0))


def _line(line):
    if line.geom_type == "MultiLineString":
        line = shapely.line_merge(line)
    if line.geom_type != "LineString" or line.is_empty:
        raise ValueError("траса має бути однією суцільною лінією (після злиття частин лишилось кілька)")
    return line


def _unit(v):
    n = np.hypot(*v)
    return v / n if n else v


def _positive(spec, field) -> float:
    v = spec.get(field)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise ValueError(f"ключ «{spec['key']}»: «{field}» — обов'язкове число > 0")
    return float(v)


def _bins(b, field):
    if b is None:
        return None
    if not isinstance(b, list) or not b or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in b) \
            or any(a >= c for a, c in zip(b, b[1:])):
        raise ValueError(f"«{field}» — непорожній список чисел за зростанням")
    return [float(x) for x in b]


def _labels(v, bins, lo):
    """Підписи інтервалів: «lo–b0» (або «<b0», якщо lo нема), «b0–b1», …, «>bn»; NaN → None."""
    edges = [f"{b:g}" for b in bins]
    names = ([f"{lo:g}–{edges[0]}"] if lo is not None else [f"<{edges[0]}"]) + [f"{a}–{b}" for a, b in zip(edges, edges[1:])] + [f">{edges[-1]}"]
    idx = np.searchsorted(np.asarray(bins, float), v, side="left")
    out = np.array([names[i] for i in idx], object)
    out[np.isnan(v)] = None
    return out
