"""Пошук ділянок за умовою (покрив + схил + рослинність + відстань до доріг і води + форми рельєфу)."""
from __future__ import annotations
import math
import numpy as np
import shapely
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt, label
from shapely.geometry import shape
from .. import ops
from . import cover as cover_mod, landform as landform_mod, raster, vector
from .region import Region


def find(region: Region, zone, cover: list[str] | None = None, slope_min_pct: float | None = None, slope_max_pct: float | None = None,
         canopy_min_m: float | None = None, canopy_max_m: float | None = None, road_dist_min_m: float | None = None,
         road_dist_max_m: float | None = None, water_dist_min_m: float | None = None, water_dist_max_m: float | None = None,
         landform: list[str] | None = None, elev_min_m: float | None = None, elev_max_m: float | None = None,
         aspect: list[str] | None = None, min_area_m2: float = 10_000, max_cells: int = 4_000_000) -> dict:
    """zone — полігон пошуку. cover — назви класів із cover.CLASSES («ліс», «рілля»...) або коди;
    landform — назви з landform.LANDFORMS; elev_*_m — висота над рівнем моря; aspect — куди дивиться схил (ops.WINDS: «північ»…
    «північний захід», сектор ±22,5°; рівні ділянки зі схилом < ASPECT_FLAT_PCT не мають експозиції). Усі умови через «і»; None = умова не діє.
    Повертає {"geometry": shapely (Multi)Polygon | None, "area_km2", "parts", "share_of_zone", "res_m",
              "conditions": текст умов українською, "sources": [...]}.
    Дрібні частини < min_area_m2 відкидаються. Сітка — крок DEM (30 м) або грубіша, якщо зона велика (res_m це показує).
    Відсутній потрібний шар → LayerMissing."""
    if zone.geom_type not in ("Polygon", "MultiPolygon"):
        raise ValueError("зона пошуку має бути полігоном")
    needed = ["dem"] + (["cover"] if cover else []) + (["canopy"] if _on(canopy_min_m, canopy_max_m) else []) \
        + (["roads"] if _on(road_dist_min_m, road_dist_max_m) else []) + (["water"] if _on(water_dist_min_m, water_dist_max_m) else [])
    for l in needed:
        region.spec(l)
    cover_mod.check_geom(region, zone)
    dem = raster.read_geom(region, "dem", zone, max_cells=max_cells)
    ok = dem.mask(zone) & ~np.isnan(dem.data)
    text = []
    if cover:
        codes = [_cover_code(c) for c in cover]
        ok &= np.isin(raster.read(region, "cover", None, like=dem).data, codes)
        text.append(" або ".join(cover_mod.cover_class_name(c) for c in codes))
    if _on(slope_min_pct, slope_max_pct):
        ok &= _between(raster.slope_pct(dem), slope_min_pct, slope_max_pct)
        text.append(_range_text("схил", slope_min_pct, slope_max_pct, " %"))
    if _on(canopy_min_m, canopy_max_m):
        ok &= _between(raster.read(region, "canopy", None, like=dem, resampling="average").data, canopy_min_m, canopy_max_m)
        text.append(_range_text("висота рослинності", canopy_min_m, canopy_max_m, " м"))
    for layer, lo, hi, what in (("roads", road_dist_min_m, road_dist_max_m, "доріг"), ("water", water_dist_min_m, water_dist_max_m, "води")):
        if _on(lo, hi):
            ok &= _between(_distance(region, layer, dem, max(v for v in (lo, hi) if v is not None)), lo, hi)
            text.append(_dist_text(what, lo, hi))
    if _on(elev_min_m, elev_max_m):
        ok &= _between(dem.data, elev_min_m, elev_max_m)
        text.append(_range_text("висота", elev_min_m, elev_max_m, " м"))
    if aspect:
        bad = [a for a in aspect if a not in ops.WINDS]
        if bad:
            raise ValueError(f"невідома експозиція {bad}; доступні: {', '.join(ops.WINDS)}")
        sector = (np.floor((raster.aspect_deg(dem) + 22.5) / 45) % 8).astype(int)
        ok &= np.isin(sector, [ops.WINDS.index(a) for a in aspect]) & (raster.slope_pct(dem) >= ASPECT_FLAT_PCT)
        text.append("схили на " + " або ".join(aspect))
    if landform:
        idx = [_landform_code(n) for n in landform]
        try:
            grid = landform_mod.landform_grid(dem)
        except NotImplementedError:
            raise ValueError("умова за формами рельєфу поки недоступна: класифікацію рельєфу ще не підключено") from None
        ok &= np.isin(grid, idx)
        text.append(" або ".join(landform_mod.LANDFORMS[i] for i in idx))

    geom = None
    lab, _ = label(ok)                                       # ті самі 4-зв'язні частини, що дає shapes()
    big = np.bincount(lab.ravel()) * dem.cell_area_m2 >= min_area_m2 * 0.5
    big[0] = False
    ok = big[lab]
    if ok.any():
        polys = np.array([shape(g) for g, v in shapes(ok.astype(np.uint8), mask=ok, transform=dem.transform) if v])
        polys = shapely.intersection(shapely.simplify(polys, min(dem.dlon, dem.dlat) / 2), zone)
        parts = [p for p in shapely.get_parts(polys) if p.geom_type == "Polygon" and ops.area_m2(p) >= min_area_m2]
        geom = (parts[0] if len(parts) == 1 else shapely.MultiPolygon(parts)) if parts else None
    area = ops.area_m2(geom) if geom is not None else 0.0
    zone_area = ops.area_m2(zone)
    return {"geometry": geom, "area_km2": round(area / 1e6, 3), "parts": len(shapely.get_parts(geom)) if geom is not None else 0,
            "share_of_zone": round(area / zone_area, 4) if zone_area else 0.0, "res_m": round((dem.dx_m + dem.dy_m) / 2),
            "conditions": "; ".join(text) if text else "без умов (уся зона)",
            "sources": [region.source(l) for l in dict.fromkeys(needed)]}


ASPECT_FLAT_PCT = 2.0   # рівніші клітини експозиції не мають


def _on(lo, hi) -> bool:
    return lo is not None or hi is not None


def _between(a, lo, hi):
    m = ~np.isnan(a)
    if lo is not None:
        m &= a >= lo
    if hi is not None:
        m &= a <= hi
    return m


def _cover_code(c) -> int:
    names = {v: k for k, v in cover_mod.CLASSES.items()}
    if c in names:
        return names[c]
    try:
        if int(c) in cover_mod.CLASSES:
            return int(c)
    except (TypeError, ValueError):
        pass
    raise ValueError(f"невідомий клас покриву «{c}»; доступні: {', '.join(cover_mod.CLASSES.values())}")


def _landform_code(n) -> int:
    if n not in landform_mod.LANDFORMS:
        raise ValueError(f"невідома форма рельєфу «{n}»; доступні: {', '.join(landform_mod.LANDFORMS)}")
    return landform_mod.LANDFORMS.index(n)


def _distance(region, layer, win, pad_m):
    """Відстань, м, від центру кожної клітини вікна до найближчого об'єкта шару (inf, якщо в межах pad_m нічого)."""
    py, px = math.ceil(pad_m / win.dy_m) + 1, math.ceil(pad_m / win.dx_m) + 1
    rows, cols = win.shape[0] + 2 * py, win.shape[1] + 2 * px
    tr = Affine(win.dlon, 0, win.lon0 - px * win.dlon, 0, -win.dlat, win.lat0 + py * win.dlat)
    b = win.bounds
    bbox = (b[0] - px * win.dlon, b[1] - py * win.dlat, b[2] + px * win.dlon, b[3] + py * win.dlat)
    feats = [g for g, _ in vector.query(region, layer, bbox=bbox)]
    hit = rasterize(feats, out_shape=(rows, cols), transform=tr, fill=0, default_value=1, all_touched=True, dtype=np.uint8) \
        if feats else np.zeros((1, 1), np.uint8)
    if not hit.any():
        return np.full(win.shape, np.inf, np.float32)
    d = distance_transform_edt(hit == 0, sampling=(win.dy_m, win.dx_m))
    return d[py:py + win.shape[0], px:px + win.shape[1]].astype(np.float32)


def _range_text(what, lo, hi, unit):
    if lo is not None and hi is not None:
        return f"{what} {lo:g}–{hi:g}{unit}"
    return f"{what} до {hi:g}{unit}" if hi is not None else f"{what} від {lo:g}{unit}"


def _dist_text(what, lo, hi):
    if lo is not None and hi is not None:
        return f"{lo:g}–{hi:g} м від {what}"
    return f"не далі {hi:g} м від {what}" if hi is not None else f"далі {lo:g} м від {what}"
