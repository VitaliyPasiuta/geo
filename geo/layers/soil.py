"""Ґрунти (SoilGrids 250 м: soil_clay, soil_sand, soil_silt, %).
Без висновку про прохідність — лише склад."""
from __future__ import annotations
import numpy as np
from .. import ops
from . import raster
from .cover import check_geom, line_samples, runs, zone_mask
from .region import Region

NOTE = "модельна оцінка складу ґрунту з кроком 250 м, без вологості й сезону; прохідність з неї не випливає"
LAYERS = ("soil_clay", "soil_sand", "soil_silt")

# USDA → українська назва:
# sand пісок · loamy sand суглинистий пісок · sandy loam супісок · loam суглинок · silt loam пилуватий суглинок ·
# silt пил · sandy clay loam піщано-глинистий суглинок · clay loam глинистий суглинок ·
# silty clay loam пилувато-глинистий суглинок · sandy clay піщана глина · silty clay пилувата глина · clay глина


def texture_class(clay: float, sand: float, silt: float) -> str:
    """Клас механічного складу за трикутником USDA, українською (глина, суглинок, супісок, пісок, ...)."""
    t = clay + sand + silt
    if not t > 0:
        return "немає даних"
    clay, sand, silt = (100 * v / t for v in (clay, sand, silt))   # SoilGrids дає суму ≈ 100, не рівно
    if silt + 1.5 * clay < 15:
        return "пісок"
    if silt + 2 * clay < 30:
        return "суглинистий пісок"
    if (7 <= clay < 20 and sand > 52) or (clay < 7 and silt < 50):
        return "супісок"
    if 7 <= clay < 27 and 28 <= silt < 50 and sand <= 52:
        return "суглинок"
    if silt >= 80 and clay < 12:
        return "пил"
    if silt >= 50 and clay < 27:
        return "пилуватий суглинок"
    if 20 <= clay < 35 and silt < 28 and sand > 45:
        return "піщано-глинистий суглинок"
    if clay >= 35 and sand > 45:
        return "піщана глина"
    if 27 <= clay < 40:
        return "глинистий суглинок" if sand > 20 else "пилувато-глинистий суглинок"
    if clay >= 40:
        return "пилувата глина" if silt >= 40 else "глина"
    return "суглинок"   # вузькі щілини між межами (напр., глина 20–27 %, пісок ≤ 45 %, мул < 28 %)


def composition(region: Region, geom) -> dict:
    """Polygon → {"clay_pct","sand_pct","silt_pct","texture","textures": [{"name","share"}], "res_m": 250, "note": NOTE, "sources"}
    Line → те саме + "segments": [{"from_km","to_km","texture"}] (щонайбільше 20)
    Point → {"clay_pct","sand_pct","silt_pct","texture","note","sources"}"""
    for l in LAYERS:
        region.spec(l)
    check_geom(region, geom)
    sources = [region.source(l) for l in LAYERS]
    if geom.geom_type == "Point":
        c, s, si = (float(raster.sample(region, l, geom.x, geom.y)[0]) for l in LAYERS)
        return {**_pct(c, s, si), "note": NOTE, "sources": sources}
    line = geom.geom_type in ("LineString", "MultiLineString")
    win = raster.read_geom(region, "soil_clay", geom, pad_m=300)
    grids = [win.data] + [raster.read(region, l, None, like=win).data for l in LAYERS[1:]]
    if line:
        lon, lat, lo, hi = line_samples(geom, step_m=50, max_n=2000)
        r, c = (np.clip(np.rint(v).astype(int), 0, n - 1) for v, n in zip(win.lonlat_to_rc(lon, lat), win.shape))
        vals = np.stack([g[r, c] for g in grids], 1)
        w = hi - lo
    else:
        m = zone_mask(win, geom)
        vals = np.stack([g[m] for g in grids], 1)
        w = np.ones(len(vals))
    ok = ~np.isnan(vals).any(1)
    if not ok.any():
        return {"missing": "немає даних про ґрунт у цій геометрії", "note": NOTE, "sources": sources}
    names = np.array([texture_class(*v) if k else "немає даних" for v, k in zip(vals, ok)])
    mean = (vals[ok] * w[ok, None]).sum(0) / w[ok].sum()
    u = np.unique(names[ok])
    shares = sorted(({"name": str(n), "share": round(float(w[names == n].sum() / w[ok].sum()), 4)} for n in u), key=lambda d: -d["share"])
    out = {**_pct(*mean), "textures": shares, "res_m": 250, "note": NOTE, "sources": sources}
    if line:
        scale = ops.length_m(geom) / hi[-1]
        out["segments"] = [{"from_km": round(float(a * scale) / 1000, 3), "to_km": round(float(b * scale) / 1000, 3), "texture": str(k)}
                           for k, a, b in runs(names, lo, hi, 250.0, 20)]
    return out


def _pct(clay, sand, silt) -> dict:
    if np.isnan([clay, sand, silt]).any():
        return {"clay_pct": None, "sand_pct": None, "silt_pct": None, "texture": "немає даних"}
    clay, sand, silt = (round(float(v), 1) for v in (clay, sand, silt))   # клас — з тих самих чисел, що бачить модель
    return {"clay_pct": clay, "sand_pct": sand, "silt_pct": silt, "texture": texture_class(clay, sand, silt)}
