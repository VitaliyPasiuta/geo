"""Синтетичний район для тестів шарів місцевості (без мережі й без реальних даних).

Рамка 37.0–37.1 сх. д., 48.0–48.1 пн. ш. (≈ 7,4 × 11 км):
- dem (1″ ≈ 21×31 м): площина 150 м, пагорб +80 м у північно-східній чверті (вершина ≈ 37.075, 48.075),
  балка глибиною 25 м уздовж lat 48.03 (захід → схід, дно спадає на схід на 10 м);
- cover (1/3″ ≈ 7×10 м): захід (lon < 37.05) — ліс 10, схід — рілля 40, смуга води 80 по дну балки (±60 м),
  квадрат забудови 50 біля 37.06, 48.06 (≈ 400 м);
- canopy: 15 м у лісі, 0 решта; water_seasonality: 12 у смузі води, 5 у ставку біля 37.08, 48.015;
- forest_loss: 22 (тобто 2022) у квадраті 37.01–37.02, 48.07–48.08, 0 решта;
- soil_clay / soil_sand / soil_silt (0.0025°): 30 / 20 / 50 (%) — суглинок;
- roads: дорога N–S по lon 37.05 (class track, міст через балку), дорога W–E по lat 48.09 (class tertiary, surface asphalt);
- water: річка «Тестова» по lat 48.03 (class river), пересихаючий струмок N–S по lon 37.02 (class stream, intermittent yes);
- rail: колія W–E по lat 48.05; places: «Тестове» (village) у 37.06, 48.06; landuse: forest-полігон західної половини.
build_region(tmp, layers=None) — layers обмежує набір (перевірка «відсутній шар»).
"""
from __future__ import annotations
import json
import os
import duckdb
import numpy as np
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

BBOX = (37.0, 48.0, 37.1, 48.1)
PEAK = (37.075, 48.075)
VALLEY_LAT = 48.03
TOWN = (37.06, 48.06)
ALL = ("dem", "cover", "canopy", "water_seasonality", "forest_loss", "soil_clay", "soil_sand", "soil_silt",
       "roads", "water", "rail", "places", "landuse")
META = {
    "dem": {"kind": "raster", "files": "dem/*.tif", "source": "synthetic DEM", "year": "2015", "res_m": 30, "units": "m"},
    "cover": {"kind": "raster", "files": "cover/*.tif", "source": "synthetic WorldCover", "year": "2021", "res_m": 10},
    "canopy": {"kind": "raster", "files": "canopy/*.tif", "source": "synthetic canopy", "year": "2020", "res_m": 10, "units": "m"},
    "water_seasonality": {"kind": "raster", "files": "gsw/*.tif", "source": "synthetic GSW", "year": "1984–2021", "res_m": 30},
    "forest_loss": {"kind": "raster", "files": "gfc/*.tif", "source": "synthetic GFC", "year": "2001–2024", "res_m": 30},
    "soil_clay": {"kind": "raster", "files": "soil/clay.tif", "source": "synthetic SoilGrids", "year": "2020", "res_m": 250, "units": "%"},
    "soil_sand": {"kind": "raster", "files": "soil/sand.tif", "source": "synthetic SoilGrids", "year": "2020", "res_m": 250, "units": "%"},
    "soil_silt": {"kind": "raster", "files": "soil/silt.tif", "source": "synthetic SoilGrids", "year": "2020", "res_m": 250, "units": "%"},
    "roads": {"kind": "vector", "files": "osm/roads.parquet", "source": "synthetic OSM", "year": "2026"},
    "water": {"kind": "vector", "files": "osm/water.parquet", "source": "synthetic OSM", "year": "2026"},
    "rail": {"kind": "vector", "files": "osm/rail.parquet", "source": "synthetic OSM", "year": "2026"},
    "places": {"kind": "vector", "files": "osm/places.parquet", "source": "synthetic OSM", "year": "2026"},
    "landuse": {"kind": "vector", "files": "osm/landuse.parquet", "source": "synthetic OSM", "year": "2026"},
}


def _grid(step):
    n = int(round((BBOX[2] - BBOX[0]) / step))
    lon = BBOX[0] + (np.arange(n) + 0.5) * step
    lat = BBOX[3] - (np.arange(n) + 0.5) * step
    return np.meshgrid(lon, lat), n


def _write(path, arr, step, dtype, nodata):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1, dtype=dtype, crs="EPSG:4326",
                       transform=from_origin(BBOX[0], BBOX[3], step, step), nodata=nodata, compress="deflate") as d:
        d.write(arr.astype(dtype), 1)


def dem_value(lon, lat):
    hill = 80 * np.exp(-(((lon - PEAK[0]) / 0.012) ** 2 + ((lat - PEAK[1]) / 0.008) ** 2))
    valley = -25 * np.exp(-((lat - VALLEY_LAT) / 0.0025) ** 2) * (1 + 0.4 * (lon - BBOX[0]) / 0.1)
    return 150 + hill + valley


def _vector(path, items):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    con = duckdb.connect()
    con.execute("create table t(geom blob, minx double, miny double, maxx double, maxy double, class varchar, name varchar, tags varchar)")
    rows = []
    for g, cls, name, tags in items:
        b = g.bounds
        rows.append([shapely.to_wkb(g), b[0], b[1], b[2], b[3], cls, name, json.dumps(tags, ensure_ascii=False) if tags else None])
    con.executemany("insert into t values (?,?,?,?,?,?,?,?)", rows)
    con.execute(f"copy (select * from t order by floor(minx), floor(miny)) to '{path}' (format parquet)")


def build_region(root: str, layers=None, name: str = "test") -> str:
    layers = tuple(layers or ALL)
    (lon, lat), _ = _grid(1 / 3600)
    if "dem" in layers:
        _write(f"{root}/dem/dem.tif", dem_value(lon, lat), 1 / 3600, "float32", -9999)
    (lon10, lat10), _ = _grid(1 / 10800)
    water = np.abs(lat10 - VALLEY_LAT) < 60 / 110574
    forest = lon10 < 37.05
    if "cover" in layers:
        c = np.where(forest, 10, 40)
        c = np.where((np.abs(lon10 - TOWN[0]) < 0.0027) & (np.abs(lat10 - TOWN[1]) < 0.0018), 50, c)
        _write(f"{root}/cover/cover.tif", np.where(water, 80, c), 1 / 10800, "uint8", 0)
    if "canopy" in layers:
        _write(f"{root}/canopy/canopy.tif", np.where(forest & ~water, 15, 0), 1 / 10800, "uint8", 255)
    if "water_seasonality" in layers:
        pond = np.hypot((lon - 37.08) * 74000, (lat - 48.015) * 110574) < 150
        w30 = np.abs(lat - VALLEY_LAT) < 60 / 110574
        _write(f"{root}/gsw/gsw.tif", np.where(w30, 12, np.where(pond, 5, 0)), 1 / 3600, "uint8", 255)
    if "forest_loss" in layers:
        loss = (lon > 37.01) & (lon < 37.02) & (lat > 48.07) & (lat < 48.08)
        _write(f"{root}/gfc/gfc.tif", np.where(loss, 22, 0), 1 / 3600, "uint8", 255)
    (lon_s, _), n_s = _grid(0.0025)
    for key, v in (("soil_clay", 30), ("soil_sand", 20), ("soil_silt", 50)):
        if key in layers:
            _write(f"{root}/soil/{key.split('_')[1]}.tif", np.full((n_s, n_s), v), 0.0025, "float32", -9999)
    if "roads" in layers:
        _vector(f"{root}/osm/roads.parquet", [
            (LineString([(37.05, 48.0), (37.05, 48.028)]), "track", None, {"tracktype": "grade3"}),
            (LineString([(37.05, 48.028), (37.05, 48.032)]), "track", None, {"bridge": "yes"}),
            (LineString([(37.05, 48.032), (37.05, 48.1)]), "track", None, {"tracktype": "grade3"}),
            (LineString([(37.0, 48.09), (37.1, 48.09)]), "tertiary", "Тестова вулиця", {"surface": "asphalt"})])
    if "water" in layers:
        _vector(f"{root}/osm/water.parquet", [
            (LineString([(37.0, VALLEY_LAT), (37.1, VALLEY_LAT)]), "river", "Тестова", {}),
            (LineString([(37.02, 48.1), (37.02, VALLEY_LAT)]), "stream", None, {"intermittent": "yes"})])
    if "rail" in layers:
        _vector(f"{root}/osm/rail.parquet", [(LineString([(37.0, 48.05), (37.1, 48.05)]), "rail", None, {"gauge": "1520"})])
    if "places" in layers:
        _vector(f"{root}/osm/places.parquet", [(Point(*TOWN), "village", "Тестове", {})])
    if "landuse" in layers:
        _vector(f"{root}/osm/landuse.parquet", [(box(37.0, 48.0, 37.05, 48.1), "forest", None, {"leaf_type": "broadleaved"})])
    meta = {"name": name, "title": f"Тестовий район {name}", "bbox": list(BBOX), "tiles": [[37, 48]],
            "layers": {k: v for k, v in META.items() if k in layers}}
    os.makedirs(root, exist_ok=True)
    with open(f"{root}/region.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return root
