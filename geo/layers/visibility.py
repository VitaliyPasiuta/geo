"""Видимість на вимогу з висот і висоти рослинності — без готових таблиць, будь-де в районі."""
from __future__ import annotations
import math
import time
import numpy as np
import shapely
from rasterio.features import shapes
from scipy.ndimage import binary_erosion, map_coordinates
from shapely.geometry import shape
from . import raster
from .raster import M_PER_DEG_LAT, m_per_deg_lon
from .region import Region
from ..ops import WINDS  # ті самі назви напрямків, що й heading_name
from .cover import FOREST_CANOPY_M

VEG_FACTOR = 0.5   # частка висоти рослинності, що додається до моделі поверхні (GLO-30 — DSM, частково вже містить крони)
K_REFR, R_EARTH = 0.13, 6_371_000.0
NEAR_M = 50.0              # під кронами огляд — лише найближчі клітини
MAX_CELLS = 360_000        # вікно ≤ 600×600: r=3 км — нативні 30 м, r=10 км — ≈35 м
LOW = -1e4                 # NaN у поверхні — не перешкода


def _drop(d):
    return (1.0 - K_REFR) * np.square(d) / (2.0 * R_EARTH)


def _layers(region: Region, bbox, vegetation: bool, max_cells: int = MAX_CELLS):
    """(ground, surface, canopy | None, dem_window, assumptions, sources)."""
    dem = raster.read(region, "dem", bbox, max_cells=max_cells, resampling="bilinear")
    notes, src = [], [region.source("dem")]
    canopy = None
    if vegetation and region.has("canopy"):
        canopy = np.nan_to_num(raster.read(region, "canopy", bbox, like=dem, resampling="average").data, nan=0.0)
        # why: ETH canopy дає 2–6 м шуму в полях; без порогу «крони» з'являються навколо кожного спостерігача й гасять огляд
        canopy = np.where(canopy >= FOREST_CANOPY_M, canopy, 0.0)
        if region.has("cover"):   # і в луках/забудові там половина клітин ≥ 5 м — крони беремо лише там, де покрив каже «ліс/чагарники»
            cov = raster.read(region, "cover", bbox, like=dem).data
            canopy = np.where(np.isin(cov, (10, 20)), canopy, 0.0)
            src.append(region.source("cover"))
        src.append(region.source("canopy"))
        notes.append(f"поверхня = рельєф + {VEG_FACTOR:g}·висота рослинності (DEM уже частково містить крони)")
    elif vegetation:
        notes.append("шару висоти рослинності немає — рослинність не врахована, лише рельєф")
    else:
        notes.append("рослинність не врахована на запит — лише рельєф")
    ground = dem.data.astype(np.float64)
    surface = ground + (VEG_FACTOR * canopy if canopy is not None else 0.0)
    notes.append(f"кривина Землі з рефракцією k={K_REFR}")
    return ground, surface, canopy, dem, notes, src


def _bbox(lon, lat, r):
    pl, pt = r / m_per_deg_lon(lat), r / M_PER_DEG_LAT
    return (lon - pl, lat - pt, lon + pl, lat + pt)


def viewshed(region: Region, lon: float, lat: float, range_m: float = 3000, observer_height_m: float = 1.7,
             target_height_m: float = 2.0, vegetation: bool = True) -> dict:
    """Що видно з точки (симетрично: звідки видно точку за тих самих висот).
    {"geometry": shapely (Multi)Polygon | None, "visible_area_km2", "fraction_of_circle", "by_direction": {"Пн": share, ...8},
     "observer_elevation_m", "observer_under_canopy": bool, "vegetation_used": bool, "res_m", "elapsed_ms",
     "assumptions": [текст], "sources"}.
    vegetation=True і шар canopy є → поверхня = DEM + VEG_FACTOR·canopy; спостерігач/ціль під кронами (canopy > висоти) —
    огляд обмежується найближчими клітинами. Без шару canopy — лише рельєф і примітка в assumptions."""
    t0 = time.perf_counter()
    region.check(lon, lat)
    r = float(range_m)
    ground, surface, canopy, win, notes, src = _layers(region, _bbox(lon, lat, r), vegetation)
    res = max(win.dx_m, win.dy_m)
    # метрична відстань і азимут кожної клітини від спостерігача
    clon, clat = win.rc_to_lonlat(*np.mgrid[0:win.shape[0], 0:win.shape[1]])
    east, north = (clon - lon) * m_per_deg_lon(lat), (clat - lat) * M_PER_DEG_LAT
    d, az = np.hypot(east, north), np.arctan2(east, north) % (2 * math.pi)
    circle = d <= r
    z0 = float(raster.Window(ground, win.lon0, win.lat0, win.dlon, win.dlat).sample(lon, lat))
    z_eye = z0 + observer_height_m

    # промені: n_az азимутів (крок ≤ клітини на краю кола), відліки через res; горизонт = кумулятивний максимум нахилу
    n_az, n_s = max(64, math.ceil(2 * math.pi * r / res)), max(1, math.ceil(r / res))
    a = (np.arange(n_az) + 0.5) * 2 * math.pi / n_az
    s = np.arange(1, n_s + 1) * res
    plon = lon + np.outer(np.sin(a), s) / m_per_deg_lon(lat)
    plat = lat + np.outer(np.cos(a), s) / M_PER_DEG_LAT
    rr, cc = win.lonlat_to_rc(plon, plat)
    zs = map_coordinates(np.nan_to_num(surface, nan=LOW), [rr, cc], order=1, mode="constant", cval=LOW)
    horizon = np.maximum.accumulate((zs - _drop(s) - z_eye) / s, axis=1)

    ai = np.floor(az / (2 * math.pi) * n_az).astype(int) % n_az
    k = np.floor(d / res - 0.5).astype(int) - 1          # останній відлік перед клітиною (не її власна поверхня)
    h = horizon[ai, np.clip(k, 0, n_s - 1)]
    with np.errstate(invalid="ignore", divide="ignore"):
        tgt = (ground + target_height_m - _drop(d) - z_eye) / np.maximum(d, 1e-6)
    vis = circle & ((k < 0) | (tgt >= h)) & ~np.isnan(ground)

    near = d <= max(NEAR_M, res)
    under = False
    if canopy is not None:
        under = float(raster.Window(canopy, win.lon0, win.lat0, win.dlon, win.dlat).sample(lon, lat)) > observer_height_m
        if under:
            vis &= near
            notes.append(f"спостерігач під кронами — огляд обмежено найближчими ≈{max(NEAR_M, res):.0f} м")
        hidden = canopy > target_height_m
        deep = binary_erosion(hidden, iterations=max(1, math.ceil(NEAR_M / res)), border_value=1)
        if (deep & vis & ~near).any():
            vis &= ~deep | near
        notes.append(f"ціль нижча за крони глибше ≈{NEAR_M:.0f} м від узлісся вважається невидимою")
    if np.isnan(ground[circle]).any():
        notes.append("частина кола поза даними висот — там «не видно»")

    geom = None
    if vis.any():
        polys = [shape(g) for g, _ in shapes(vis.astype(np.uint8), mask=vis, transform=win.transform)]
        geom = shapely.union_all(polys).simplify(min(win.dlon, win.dlat) / 2)
    n_circle = max(int(circle.sum()), 1)
    sector = np.floor(((np.degrees(az) + 22.5) % 360) / 45).astype(int)
    by_dir = {}
    for i, name in enumerate(WINDS):
        m = circle & (sector == i)
        by_dir[name] = round(float(vis[m].sum()) / max(int(m.sum()), 1), 3)
    return {"geometry": geom, "visible_area_km2": round(float(vis.sum()) * win.cell_area_m2 / 1e6, 3),
            "fraction_of_circle": round(float(vis.sum()) / n_circle, 3), "by_direction": by_dir,
            "observer_elevation_m": round(z0, 1), "observer_under_canopy": bool(under),
            "vegetation_used": canopy is not None, "res_m": round(res, 1),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000), "assumptions": notes, "sources": src}


def line_of_sight(region: Region, a: tuple[float, float], b: tuple[float, float], observer_height_m: float = 1.7,
                  target_height_m: float = 2.0, vegetation: bool = True) -> dict:
    """{"visible": bool, "distance_m", "blocked_at_m": float | None, "blocker": "рельєф"|"рослинність"|None,
        "clearance_m": мінімальний запас над перешкодою (від'ємний = закрито), "sources"}"""
    region.check(*a); region.check(*b)
    lat = (a[1] + b[1]) / 2
    ex, ny = (b[0] - a[0]) * m_per_deg_lon(lat), (b[1] - a[1]) * M_PER_DEG_LAT
    D = math.hypot(ex, ny)
    pad = 100.0
    bbox = (min(a[0], b[0]) - pad / m_per_deg_lon(lat), min(a[1], b[1]) - pad / M_PER_DEG_LAT,
            max(a[0], b[0]) + pad / m_per_deg_lon(lat), max(a[1], b[1]) + pad / M_PER_DEG_LAT)
    ground, surface, canopy, win, _, src = _layers(region, bbox, vegetation, max_cells=raster.DEFAULT_MAX_CELLS)
    res = min(win.dx_m, win.dy_m)
    n = max(2, math.ceil(D / (res / 2)))
    t = np.linspace(0, 1, n + 1)
    rr, cc = win.lonlat_to_rc(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    zg, zs = (map_coordinates(np.nan_to_num(x, nan=LOW), [rr, cc], order=1, mode="nearest") for x in (ground, surface))
    dist = t * D
    z_eye, z_tgt = zg[0] + observer_height_m, zg[-1] + target_height_m - _drop(D)
    line = z_eye + (z_tgt - z_eye) * t
    inner = (dist > res / 2) & (dist < D - res / 2)   # власні клітини кінців не закривають
    base = {"distance_m": round(D, 1), "sources": src}
    if D <= NEAR_M or not inner.any():
        return {"visible": True, "blocked_at_m": None, "blocker": None, "clearance_m": None, **base}
    clr_t = (line - (zg - _drop(dist)))[inner]
    clr_s = (line - (zs - _drop(dist)))[inner]
    di = dist[inner]
    for clr, who in ((clr_t, "рельєф"), (clr_s, "рослинність")):
        if (clr < 0).any():
            return {"visible": False, "blocked_at_m": round(float(di[np.argmax(clr < 0)]), 1), "blocker": who,
                    "clearance_m": round(float(clr_s.min()), 1), **base}
    return {"visible": True, "blocked_at_m": None, "blocker": None, "clearance_m": round(float(clr_s.min()), 1), **base}
