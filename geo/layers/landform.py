"""Форми рельєфу з висот (шар dem): схили, експозиція, гребені, балки, вершини, профіль.
Схил і експозиція — raster.slope_pct / raster.aspect_deg."""
from __future__ import annotations
import numpy as np
import shapely
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import shape
from .. import ops
from . import raster
from .cover import cover_class_name
from .region import Region

SLOPE_CLASSES = [(0, 3, "рівнина"), (3, 8, "пологий"), (8, 15, "помірний"), (15, 30, "крутий"), (30, None, "дуже крутий")]  # %
LANDFORMS = ("вершина", "гребінь", "схил", "рівнина", "балка", "долина")
KINDS = ("ridge", "valley", "peak", "steep", "flat")

TPI_SMALL_M = 300       # вікно малого масштабу: ширина балки
TPI_LARGE_M = 1500      # вікно великого масштабу: положення відносно околиці (пагорб, долина)
TPI_HIGH_M = 5.0        # на ≥ 5 м вище за околицю 1,5 км — помітне підвищення для степу
TPI_NARROW_M = 1.0      # на ≥ 1 м нижче/вище за околицю 300 м — вузька форма (балка, маківка)
FLAT_PCT = 3.0          # межа «рівнини» з SLOPE_CLASSES
SIDE_PCT = 8.0          # від «помірного» схилу клітина — схил, хоч би де лежала
STEEP_PCT = 15.0        # «крутий» з SLOPE_CLASSES; для steep_km і kind=steep
PEAK_RADIUS_M = 500     # вершина — найвища точка в цьому радіусі
PEAK_PROMINENCE_M = 10  # і на стільки вища за найнижчу точку в ньому (наближення перевищення)
PAD_M = TPI_LARGE_M / 2 + 100
ASPECT8 = ("Пн", "ПнСх", "Сх", "ПдСх", "Пд", "ПдЗх", "Зх", "ПнЗх")


def _odd(n):
    return max(3, int(n) // 2 * 2 + 1)


def _tpi(z, valid, win, size_m):
    size = (_odd(size_m / win.dy_m), _odd(size_m / win.dx_m))
    num = ndimage.uniform_filter(np.where(valid, z, 0.0), size, mode="constant")
    den = ndimage.uniform_filter(valid.astype(np.float64), size, mode="constant")
    return z - num / np.maximum(den, 1e-9)


def _median_ref(z, valid, win, size_m):
    """Медіана висот у вікні size_m: стійка до балки поруч (середнє дало б «гребені» вздовж бровок)."""
    k = max(1, int(size_m / 15 / win.dy_m))                      # проріджуємо, щоб у вікні було ≈ 15×15 клітин
    zf = np.where(valid, z, np.nanmean(z) if valid.any() else 0.0)[::k, ::k]
    ref = ndimage.median_filter(zf, (_odd(size_m / (win.dy_m * k)), _odd(size_m / (win.dx_m * k))), mode="nearest")
    ref = np.repeat(np.repeat(ref, k, 0), k, 1)[:z.shape[0], :z.shape[1]]
    return ndimage.uniform_filter(ref, k) if k > 1 else ref


def landform_grid(win_dem):
    """(codes uint8 масив тієї ж форми, що win_dem.data; індекси в LANDFORMS, 255 = немає даних).
    Для select.find. Класифікація TPI на двох масштабах + схил."""
    z = win_dem.data.astype(np.float64)
    valid = np.isfinite(z)
    small, large = _tpi(z, valid, win_dem, TPI_SMALL_M), z - _median_ref(z, valid, win_dem, TPI_LARGE_M)
    slope = raster.slope_pct(win_dem)
    codes = np.where(slope >= FLAT_PCT, 2, 3)                                    # схил / рівнина
    low = large <= -TPI_HIGH_M
    codes = np.where(low, np.where(small <= -TPI_NARROW_M, 4, 5), codes)          # балка / долина
    high = large >= TPI_HIGH_M
    codes = np.where(high, np.where((small >= TPI_NARROW_M) & (slope < FLAT_PCT), 0, 1), codes)  # вершина / гребінь
    codes = np.where((slope >= SIDE_PCT) & (codes != 4), 2, codes)
    codes[~valid | ~np.isfinite(slope)] = 255
    return codes.astype(np.uint8)


def _peaks(win):
    """[(r, c, elev, prominence)] локальних максимумів."""
    z = win.data.astype(np.float64)
    valid = np.isfinite(z)
    if not valid.any():
        return []
    size = (_odd(2 * PEAK_RADIUS_M / win.dy_m), _odd(2 * PEAK_RADIUS_M / win.dx_m))
    # shortcut: prominence = висота над мінімумом у радіусі 500 м, а не справжнє топографічне перевищення; досить для «пагорб чи шум»
    prom = z - ndimage.minimum_filter(np.where(valid, z, np.inf), size, mode="nearest")
    cand = (z == ndimage.maximum_filter(np.where(valid, z, -np.inf), size, mode="nearest")) & (prom >= PEAK_PROMINENCE_M) & valid
    lab, n = ndimage.label(cand, np.ones((3, 3)))
    out = []
    for sl, k in zip(ndimage.find_objects(lab), range(1, n + 1)):
        rr, cc = np.nonzero(lab[sl] == k)
        r, c = rr[0] + sl[0].start, cc[0] + sl[1].start
        out.append((r, c, float(z[r, c]), float(prom[r, c])))
    return out


def _r(v, nd=1):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _point(region, p):
    region.check(p.x, p.y)
    win = raster.read_geom(region, "dem", p, pad_m=PAD_M)
    r, c = (int(np.rint(v)) for v in win.lonlat_to_rc(p.x, p.y))
    slope, asp = raster.slope_pct(win)[r, c], raster.aspect_deg(win)[r, c]
    code = int(landform_grid(win)[r, c])
    return {"elevation_m": _r(win.data[r, c]), "slope_pct": _r(slope),
            "aspect": ops.heading_name(float(asp)) if slope > FLAT_PCT else "рівно",
            "landform": LANDFORMS[code] if code < len(LANDFORMS) else None, "sources": [region.source("dem")]}


def describe(region: Region, geom) -> dict:
    """Polygon → {"elevation": {"min_m","max_m","mean_m","range_m"}, "slope": {"mean_pct","max_pct",
        "classes": [{"name","from_pct","to_pct","share","area_km2"}]}, "aspect": {"Пн": share, ...8 напрямків, для схилів > 3 %},
        "landforms": [{"name","share"}], "peaks": int, "res_m", "sources"}
    Line → profile(region, geom, n=50) у стислому вигляді (без масиву семплів: лише підсумок і ключові точки).
    Point → {"elevation_m","slope_pct","aspect","landform","sources"}."""
    if geom.geom_type == "Point":
        return _point(region, geom)
    if "Line" in geom.geom_type:
        p = profile(region, geom, n=50)
        p.pop("samples")
        return p
    rp = geom.representative_point()
    region.check(rp.x, rp.y)
    win = raster.read_geom(region, "dem", geom, pad_m=PAD_M)
    m = win.mask(geom) & np.isfinite(win.data)
    if not m.any():
        return _point(region, rp)
    z, slope = win.data[m], raster.slope_pct(win)[m]
    slope = np.where(np.isfinite(slope), slope, 0.0)                # край даних: градієнт не визначений
    km2 = win.cell_area_m2 / 1e6
    classes = []
    for lo, hi, name in SLOPE_CLASSES:
        k = int(((slope >= lo) & (slope < (hi or np.inf))).sum())
        if k:
            classes.append({"name": name, "from_pct": lo, "to_pct": hi, "share": round(k / m.sum(), 3), "area_km2": round(k * km2, 3)})
    asp = raster.aspect_deg(win)[m][slope > FLAT_PCT]
    sector = ((asp + 22.5) // 45).astype(int) % 8
    aspect = {ASPECT8[i]: round(float((sector == i).mean()), 3) for i in range(8)} if asp.size else {}
    codes = landform_grid(win)[m]
    lf = [{"name": LANDFORMS[i], "share": round(float((codes == i).mean()), 3)} for i in range(len(LANDFORMS)) if (codes == i).any()]
    peaks = sum(1 for r, c, *_ in _peaks(win) if m[r, c])
    return {"elevation": {"min_m": _r(z.min()), "max_m": _r(z.max()), "mean_m": _r(z.mean()), "range_m": _r(z.max() - z.min())},
            "slope": {"mean_pct": _r(slope.mean()), "max_pct": _r(slope.max()), "classes": classes},
            "aspect": aspect, "landforms": sorted(lf, key=lambda d: -d["share"]), "peaks": peaks,
            "res_m": round((win.dx_m + win.dy_m) / 2), "sources": [region.source("dem")]}


def features(region: Region, zone, kind: str, min_area_m2: float = 20_000, limit: int = 50) -> list[dict]:
    """kind ∈ KINDS. Повертає [{"geometry": shapely, "name": str, "props": {...метрики: area_km2 / length_km / elevation_m...}}],
    найбільші першими, щонайбільше limit. ridge / valley — лінії або полігони; peak — точки; steep / flat — полігони."""
    if kind not in KINDS:
        raise ValueError(f"невідомий kind «{kind}»; можливі: {', '.join(KINDS)}")
    win = raster.read_geom(region, "dem", zone, pad_m=PAD_M)
    inside = win.mask(zone) & np.isfinite(win.data)
    if kind == "peak":
        out = []
        for r, c, z, prom in sorted(_peaks(win), key=lambda p: -p[3]):
            if inside[r, c]:
                lon, lat = win.rc_to_lonlat(r, c)
                out.append({"geometry": shapely.Point(float(lon), float(lat)), "name": f"вершина {z:.0f} м",
                            "props": {"elevation_m": round(z, 1), "prominence_m": round(prom, 1)}})
        return out[:limit]
    slope = raster.slope_pct(win)
    codes = landform_grid(win)
    sel = {"ridge": np.isin(codes, (0, 1)), "valley": np.isin(codes, (4, 5)),
           "steep": slope >= STEEP_PCT, "flat": slope < FLAT_PCT}[kind] & inside
    tol = max(win.dlon, win.dlat)
    polys = []
    for g, _ in shapes(sel.astype(np.uint8), mask=sel, transform=win.transform, connectivity=8):
        p = shape(g).simplify(tol, preserve_topology=True)
        a = ops.area_m2(p)
        if a >= min_area_m2:
            polys.append((a, p))
    polys.sort(key=lambda t: -t[0])
    out = []
    for a, p in polys[:limit]:
        pm = win.mask(p) & inside
        if not pm.any():
            continue
        z = win.data[pm]
        name = {"ridge": "гребінь", "steep": "крутий схил", "flat": "рівнина"}.get(kind)
        if kind == "valley":
            name = "балка" if (codes[pm] == 4).sum() >= (codes[pm] == 5).sum() else "долина"
        out.append({"geometry": p, "name": name,
                    "props": {"area_km2": round(a / 1e6, 3), "elevation_min_m": _r(z.min()), "elevation_max_m": _r(z.max()),
                              "mean_slope_pct": _r(slope[pm].mean())}})
    return out


def profile(region: Region, line, n: int = 50) -> dict:
    """Профіль уздовж довільної ламаної (не лише прямої між кінцями).
    {"length_km","elevation": {"start_m","end_m","min_m","max_m"},"ascent_m","descent_m","max_slope_pct","mean_slope_pct",
     "steep_km": довжина ділянок > 15 %, "samples": [{"dist_m","elev_m","slope_pct","cover"}] (n штук; cover — назва класу або None),
     "key_points": [{"dist_m","what": "найвища точка"|"найнижча точка"|"найкрутіше місце", "elev_m"}], "sources"}"""
    x0, y0 = shapely.get_coordinates(line)[0]
    region.check(x0, y0)
    win = raster.read_geom(region, "dem", line, pad_m=100)
    to_m, to_deg = ops.local_proj(line)
    lm = to_m(line)
    total = lm.length
    step = max(min(win.dx_m, win.dy_m), total / 5000)           # крок ≈ клітина DEM, не більше 5000 точок
    d = np.linspace(0, total, max(2, int(np.ceil(total / step)) + 1))
    xy = shapely.get_coordinates(to_deg(shapely.MultiPoint(shapely.line_interpolate_point(lm, d))))
    r, c = win.lonlat_to_rc(xy[:, 0], xy[:, 1])
    z = ndimage.map_coordinates(win.data.astype(np.float64), [r, c], order=1, mode="nearest", cval=np.nan)
    dz, dd = np.diff(z), np.diff(d)
    grade = np.abs(dz) / np.maximum(dd, 1e-9) * 100
    seg_slope = np.concatenate([[grade[0]], np.maximum(grade[:-1], grade[1:]), [grade[-1]]]) if grade.size else np.zeros(1)
    idx = np.unique(np.linspace(0, len(d) - 1, max(2, n)).round().astype(int))
    sources = [region.source("dem")]
    names = [None] * len(idx)
    if region.has("cover"):
        cov = raster.sample(region, "cover", xy[idx, 0], xy[idx, 1])
        names = [None if np.isnan(v) else cover_class_name(v) for v in cov]
        sources.append(region.source("cover"))
    hi, lo, st = int(np.nanargmax(z)), int(np.nanargmin(z)), int(np.nanargmax(seg_slope))
    return {"length_km": round(total / 1000, 2),
            "elevation": {"start_m": _r(z[0]), "end_m": _r(z[-1]), "min_m": _r(np.nanmin(z)), "max_m": _r(np.nanmax(z))},
            "ascent_m": round(float(np.nansum(np.maximum(dz, 0)))), "descent_m": round(float(-np.nansum(np.minimum(dz, 0)))),
            "max_slope_pct": _r(np.nanmax(grade)) if grade.size else 0.0,
            "mean_slope_pct": _r(np.nansum(grade * dd) / max(total, 1e-9)) if grade.size else 0.0,
            "steep_km": round(float(dd[grade > STEEP_PCT].sum()) / 1000, 2),
            "samples": [{"dist_m": round(float(d[i])), "elev_m": _r(z[i]), "slope_pct": _r(seg_slope[i]), "cover": nm}
                        for i, nm in zip(idx, names)],
            "key_points": [{"dist_m": round(float(d[i])), "what": w, "elev_m": _r(z[i])}
                           for i, w in ((hi, "найвища точка"), (lo, "найнижча точка"), (st, "найкрутіше місце"))],
            "sources": sources}
