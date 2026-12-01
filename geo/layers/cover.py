"""Покрив землі (WorldCover), висота рослинності (canopy), втрати лісу (forest_loss)."""
from __future__ import annotations
import numpy as np
import shapely
from .. import ops
from . import raster
from .region import Region, LayerMissing

CLASSES = {10: "ліс", 20: "чагарники", 30: "луки й трави", 40: "рілля", 50: "забудова", 60: "голий ґрунт",
           70: "сніг і лід", 80: "вода", 90: "болота й заболочені", 95: "мангри", 100: "мохи й лишайники"}
COLORS = {10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000", 60: "#b4b4b4",
          70: "#f0f0f0", 80: "#0064c8", 90: "#0096a0", 95: "#00cf75", 100: "#fae6a0"}   # офіційна палітра WorldCover
FOREST_CANOPY_M = 5.0     # висота рослинності, від якої клітина вважається деревною
LOSS_SINCE = 21           # forest_loss = рік − 2000; карта покриву 2021 року, тож втрати з 2021 вона може не бачити
MAX_LINE_SAMPLES = 5000


def composition(region: Region, geom) -> dict:
    """Склад покриву для геометрії.
    Polygon/MultiPolygon → {"total_km2", "classes": [{"code","name","share","area_km2"}] за спаданням,
        "canopy": {"mean_m","share_over_5m","max_m"} | {"missing": текст},
        "forest_loss": {"since_2021_km2","by_year": {"2022": км², ...}} | {"missing": ...},
        "sources": [region.source(...)...]}
    LineString/MultiLineString → {"length_km", "classes": [{"code","name","share","length_km"}],
        "segments": [{"from_km","to_km","name"}] (злиті ділянки ≥ 100 м, щонайбільше 30), "sources"}
    Point → {"code","name","canopy_m","around_100m": [{"name","share"}], "sources"}
    """
    region.spec("cover")
    check_geom(region, geom)
    kind = geom.geom_type
    if kind == "Point":
        return _point(region, geom)
    if kind in ("LineString", "MultiLineString"):
        return _line(region, geom)
    if kind not in ("Polygon", "MultiPolygon"):
        raise ValueError(f"непідтримувана геометрія {kind}: потрібна точка, лінія або полігон")
    win = raster.read_geom(region, "cover", geom)
    m = zone_mask(win, geom)
    codes = win.data[m]
    codes = codes[~np.isnan(codes)]
    n = codes.size
    classes = [{"code": c, "name": cover_class_name(c), "share": round(k / n, 4), "area_km2": round(k * win.cell_area_m2 / 1e6, 3)}
               for c, k in _counts(codes)] if n else []
    return {"total_km2": round(ops.area_m2(geom) / 1e6, 3), "classes": classes,
            "canopy": _canopy(region, win, m), "forest_loss": _loss(region, win, m),
            "sources": [region.source(l) for l in ("cover", "canopy", "forest_loss") if region.has(l)]}


def cover_class_name(code) -> str:
    try:
        return CLASSES.get(int(code), f"клас {int(code)}")
    except (TypeError, ValueError):
        return "немає даних"


# ---------- спільні помічники (ними користуються soil.py і select.py) ----------

def check_geom(region: Region, geom) -> None:
    """OutsideRegion, якщо жодна з опорних точок геометрії (внутрішня точка, кути рамки) не в районі."""
    p = geom.representative_point()
    b = geom.bounds
    pts = [(p.x, p.y), (b[0], b[1]), (b[0], b[3]), (b[2], b[1]), (b[2], b[3])]
    if not any(region.covers(x, y) for x, y in pts):
        region.check(p.x, p.y)


def zone_mask(win, geom) -> np.ndarray:
    m = win.mask(geom)
    return m if m.any() else win.mask(geom.boundary)   # полігон менший за клітину — беремо клітини, яких він торкається


def line_samples(geom, step_m: float = 10.0, max_n: int = MAX_LINE_SAMPLES):
    """Рівномірні точки вздовж лінії: (lon, lat, from_m, to_m) — кожна точка представляє відрізок [from_m, to_m)."""
    to_m, to_deg = ops.local_proj(geom)
    gm = to_m(geom)
    parts = list(gm.geoms) if hasattr(gm, "geoms") else [gm]
    step = max(step_m, sum(p.length for p in parts) / max_n)
    pts, lo, hi, off = [], [], [], 0.0
    for p in parts:
        n = max(1, int(np.ceil(p.length / step)))
        s = p.length / n
        d = (np.arange(n) + 0.5) * s
        pts.append(shapely.line_interpolate_point(p, d))
        lo.append(off + d - s / 2); hi.append(off + d + s / 2)
        off += p.length
    xy = shapely.get_coordinates(to_deg(np.concatenate(pts)))
    return xy[:, 0], xy[:, 1], np.concatenate(lo), np.concatenate(hi)


def runs(keys, lo, hi, min_len: float, max_n: int) -> list[list]:
    """Послідовні ділянки [key, from_m, to_m]: короткі (< min_len) вливаються в попередню, однакові сусіди зливаються,
    далі найкоротша вливається в довшого сусіда, поки ділянок більше max_n."""
    keys = list(keys)
    cut = [0] + [i for i in range(1, len(keys)) if keys[i] != keys[i - 1]] + [len(keys)]
    merged = []
    for r in ([keys[a], lo[a], hi[b - 1]] for a, b in zip(cut[:-1], cut[1:])):
        if merged and (merged[-1][0] == r[0] or r[2] - r[1] < min_len):
            merged[-1][2] = r[2]
        elif len(merged) == 1 and merged[0][2] - merged[0][1] < min_len:
            merged[0] = [r[0], merged[0][1], r[2]]                # короткий початок — у наступну ділянку
        else:
            merged.append(r)
    while len(merged) > max_n:
        ln = [r[2] - r[1] for r in merged]
        i = int(np.argmin(ln))
        j = i - 1 if i == len(merged) - 1 or (i > 0 and ln[i - 1] >= ln[i + 1]) else i + 1
        a, b = min(i, j), max(i, j)
        merged[a] = [merged[j][0], merged[a][1], merged[b][2]]
        merged.pop(b)
        for k in (a - 1, a):                                     # злиття могло зробити сусідів однаковими
            if 0 <= k < len(merged) - 1 and merged[k][0] == merged[k + 1][0]:
                merged[k][2] = merged[k + 1][2]; merged.pop(k + 1)
                break
    return merged


def _counts(codes):
    u, k = np.unique(codes.astype(np.int32), return_counts=True)
    return sorted(zip(u.tolist(), k.tolist()), key=lambda t: -t[1])


def _missing(region: Region, layer: str):
    try:
        region.spec(layer)
        return None
    except LayerMissing as e:
        return {"missing": str(e)}


def _canopy(region, win, m):
    miss = _missing(region, "canopy")
    if miss:
        return miss
    v = raster.read(region, "canopy", None, like=win).data[m]
    v = v[~np.isnan(v)]
    if not v.size:
        return {"missing": "немає даних висоти рослинності в зоні"}
    return {"mean_m": round(float(v.mean()), 1), "share_over_5m": round(float((v > FOREST_CANOPY_M).mean()), 4),
            "max_m": round(float(v.max()), 1)}


def _loss(region, win, m):
    miss = _missing(region, "forest_loss")
    if miss:
        return miss
    v = raster.read(region, "forest_loss", None, like=win).data[m]
    v = v[~np.isnan(v) & (v > 0)]
    km2 = win.cell_area_m2 / 1e6
    by_year = {str(2000 + y): round(k * km2, 3) for y, k in sorted(_counts(v))}
    since = round(float((v >= LOSS_SINCE).sum()) * km2, 3)
    out = {"since_2021_km2": since, "by_year": by_year}
    if since > 0:
        out["warning"] = (f"після 2021 року (рік карти покриву) тут зникло ≈ {since} км² лісу — "
                          "на карті ця площа ще може значитися лісом")
    return out


def _line(region, geom):
    lon, lat, lo, hi = line_samples(geom)
    win = raster.read_geom(region, "cover", geom, pad_m=30)
    codes = win.sample(lon, lat)
    keys = np.where(np.isnan(codes), -1, codes).astype(int)
    length_km = ops.length_m(geom) / 1000
    scale = length_km * 1000 / hi[-1] if hi[-1] else 1.0      # проєкційна довжина → геодезична
    w = hi - lo
    classes = []
    for c in np.unique(keys):
        share = float(w[keys == c].sum() / w.sum())
        classes.append({"code": int(c) if c >= 0 else None, "name": cover_class_name(c if c >= 0 else None),
                        "share": round(share, 4), "length_km": round(share * length_km, 3)})
    classes.sort(key=lambda r: -r["share"])
    segs = [{"from_km": round(float(a * scale) / 1000, 3), "to_km": round(float(b * scale) / 1000, 3),
             "name": cover_class_name(k if k >= 0 else None)} for k, a, b in runs(keys, lo, hi, 100.0, 30)]
    return {"length_km": round(length_km, 3), "classes": classes, "segments": segs,
            "sources": [region.source("cover")]}


def _point(region, geom):
    code = raster.sample(region, "cover", geom.x, geom.y)[0]
    canopy = None
    if region.has("canopy"):
        v = raster.sample(region, "canopy", geom.x, geom.y)[0]
        canopy = None if np.isnan(v) else round(float(v), 1)
    zone = ops.buffer_m(geom, 100)
    win = raster.read_geom(region, "cover", zone)
    v = win.data[zone_mask(win, zone)]
    v = v[~np.isnan(v)]
    around = [{"name": cover_class_name(c), "share": round(k / v.size, 3)} for c, k in _counts(v)] if v.size else []
    return {"code": None if np.isnan(code) else int(code), "name": cover_class_name(None if np.isnan(code) else code),
            "canopy_m": canopy, "around_100m": around,
            "sources": [region.source(l) for l in ("cover", "canopy") if region.has(l)]}
