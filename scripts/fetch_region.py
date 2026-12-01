"""Збирає теку району (region.json + растри по тайлах 1° + вектори OSM) з відкритих джерел.

  .venv/bin/python scripts/fetch_region.py --out data/regions/east --name east --tiles 37,48 36,48
  .venv/bin/python scripts/fetch_region.py --out data/regions/x --name x --bbox 37.38,48.77,37.55,48.87 \
      --from-geojson data/osm

Растри читаються вікном із віддалених COG/GeoTIFF через /vsicurl (без завантаження цілих тайлів 3°/10°),
обрізаються до тайла 1° (або до перетину тайла з --bbox) і пишуться як GeoTIFF EPSG:4326, tiled + deflate.
Повторний запуск пропускає готові файли. Формат теки — geo/layers/region.py.
"""
from __future__ import annotations
import argparse
import glob
import json
import math
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

os.environ.setdefault("GDAL_HTTP_USERAGENT", "Mozilla/5.0 (compatible; GDAL)")
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "3")
os.environ.setdefault("VSI_CACHE", "TRUE")

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import from_bounds

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from geo.layers.cover import CLASSES  # noqa: E402

HANSEN = "GFC-2025-v1.13"
SOIL_RES = 0.0025
SOIL_DEPTHS = (("0-5cm", 5), ("5-15cm", 10), ("15-30cm", 15))


def _f3(v):  # кут тайла 3° (WorldCover, ETH): SW-кут, кратний 3
    return int(v // 3 * 3)


def _url_dem(lon, lat):
    t = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
    return f"https://copernicus-dem-30m.s3.amazonaws.com/{t}/{t}.tif"


def _url_cover(lon, lat):
    return f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{_f3(lat):02d}E{_f3(lon):03d}_Map.tif"


def _url_canopy(lon, lat):
    # libdrive (ETH) віддає діапазони байтів, тож /vsicurl читає лише потрібні блоки
    return ("https://libdrive.ethz.ch/index.php/s/cO8or7iOe5dT2Rt/download?path=%2F3deg_cogs&files="
            f"ETH_GlobalCanopyHeight_10m_2020_N{_f3(lat):02d}E{_f3(lon):03d}_Map.tif")


def _nw10(lon, lat):  # тайли 10° GSW/Hansen названі за NW-кутом
    return int(lon // 10 * 10), int(lat // 10 * 10 + 10)


def _url_gsw(lon, lat):
    x, y = _nw10(lon, lat)
    return f"https://storage.googleapis.com/global-surface-water/downloads2021/seasonality/seasonality_{x}E_{y}Nv1_4_2021.tif"


def _url_gfc(lon, lat):
    x, y = _nw10(lon, lat)
    return f"https://storage.googleapis.com/earthenginepartners-hansen/{HANSEN}/Hansen_{HANSEN}_lossyear_{y}N_{x:03d}E.tif"


def _url_soil(prop, depth):
    return f"https://files.isric.org/soilgrids/latest/data/{prop}/{prop}_{depth}_mean.vrt"


# name → (тека, url(lon,lat), dtype, nodata, meta для region.json)
RASTERS = {
    "dem": ("dem", _url_dem, "float32", -9999.0, {
        "source": "Copernicus DEM GLO-30 (DSM), AWS open data", "year": "2011–2015", "res_m": 30, "units": "m",
        "license": "Copernicus DEM licence (free use with attribution): © DLR e.V. 2010-2014 and © Airbus Defence and "
                   "Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA"}),
    "cover": ("cover", _url_cover, "uint8", 0, {
        "source": "ESA WorldCover 10m 2021 v200", "year": "2021", "res_m": 10,
        "license": "CC BY 4.0, © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021)",
        "classes": {str(k): v for k, v in CLASSES.items()}}),
    "canopy": ("canopy", _url_canopy, "uint8", 255, {
        "source": "ETH Global Canopy Height 10m 2020 (Lang et al. 2023)", "year": "2020", "res_m": 10, "units": "m",
        "license": "CC BY 4.0"}),
    "water_seasonality": ("gsw", _url_gsw, "uint8", 255, {
        "source": "JRC Global Surface Water v1.4 seasonality", "year": "1984–2021", "res_m": 30, "units": "months",
        "license": "Copernicus programme, free use with attribution: Source: EC JRC/Google"}),
    "forest_loss": ("gfc", _url_gfc, "uint8", 255, {
        "source": f"Hansen/UMD/Google/USGS/NASA Global Forest Change {HANSEN} lossyear", "year": "2001–2025", "res_m": 30,
        "units": "year-2000", "license": "CC BY 4.0"}),
}
SOILS = {f"soil_{p}": p for p in ("clay", "sand", "silt")}
SOIL_META = {"source": "ISRIC SoilGrids 2.0 (mean, 0–30 cm thickness-weighted)", "year": "2020", "res_m": 250, "units": "%",
             "license": "CC BY 4.0"}
OSM_META = {"source": "OpenStreetMap", "license": "ODbL 1.0, © OpenStreetMap contributors"}
ALL_LAYERS = list(RASTERS) + ["soil"]
_print_lock = threading.Lock()


def vsi(url):  # URL із query string /vsicurl приймає лише в закодованій формі
    return "/vsicurl?url=" + quote(url, safe="") if "?" in url else "/vsicurl/" + url


def log(*a):
    with _print_lock:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


def tname(lon, lat):
    return f"N{lat:02d}E{lon:03d}"


def _profile(dtype, nodata, w, h, transform):
    return {"driver": "GTiff", "dtype": dtype, "nodata": nodata, "width": w, "height": h, "count": 1, "crs": "EPSG:4326",
            "transform": transform, "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate",
            "predictor": 3 if dtype == "float32" else 2, "zlevel": 6, "BIGTIFF": "IF_SAFER"}


def _write(path, arr, prof):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with rasterio.open(tmp, "w", **prof) as d:
        d.write(arr, 1)
    os.replace(tmp, path)  # атомарно: недописаний файл не вважається готовим


def fetch_crop(name, ext, path):
    folder, url_fn, dtype, nodata, _ = RASTERS[name]
    lon, lat = int(math.floor(ext[0])), int(math.floor(ext[1]))
    with rasterio.open(vsi(url_fn(lon, lat))) as s:
        win = from_bounds(*ext, transform=s.transform).round_offsets().round_lengths()
        arr = s.read(1, window=win, boundless=True, fill_value=s.nodata if s.nodata is not None else nodata)
        if s.nodata is not None and s.nodata != nodata:
            arr = np.where(arr == s.nodata, nodata, arr)
        tr = s.window_transform(win)
    _write(path, arr.astype(dtype), _profile(dtype, nodata, arr.shape[1], arr.shape[0], tr))


def fetch_soil(ext, paths):
    w, h = max(1, math.ceil(round((ext[2] - ext[0]) / SOIL_RES, 6))), max(1, math.ceil(round((ext[3] - ext[1]) / SOIL_RES, 6)))
    tr = from_origin(ext[0], ext[3], SOIL_RES, SOIL_RES)
    for key, prop in SOILS.items():
        if os.path.exists(paths[key]):
            continue
        acc = np.zeros((h, w), np.float32)
        for depth, thick in SOIL_DEPTHS:
            part = np.full((h, w), np.nan, np.float32)
            with rasterio.open(vsi(_url_soil(prop, depth))) as s:
                reproject(rasterio.band(s, 1), part, src_transform=s.transform, src_crs=s.crs, src_nodata=s.nodata,
                          dst_transform=tr, dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
            acc += part * thick
        out = acc / sum(t for _, t in SOIL_DEPTHS) / 10.0  # г/кг → %
        _write(paths[key], np.where(np.isnan(out), -9999.0, out).astype("float32"), _profile("float32", -9999.0, w, h, tr))


def raster_tasks(out, tiles, bbox, layers):
    """[(опис, fn, args, [файли])] для того, чого ще немає."""
    tasks = []
    for lon, lat in tiles:
        ext = (max(lon, bbox[0]), max(lat, bbox[1]), min(lon + 1, bbox[2]), min(lat + 1, bbox[3]))
        if ext[0] >= ext[2] or ext[1] >= ext[3]:
            continue
        for name in layers:
            if name in RASTERS:
                p = os.path.join(out, RASTERS[name][0], tname(lon, lat) + ".tif")
                if not os.path.exists(p):
                    tasks.append((f"{name} {tname(lon, lat)}", fetch_crop, (name, ext, p), [p]))
            elif name == "soil":
                ps = {k: os.path.join(out, "soil", f"{p}_{tname(lon, lat)}.tif") for k, p in SOILS.items()}
                if not all(map(os.path.exists, ps.values())):
                    tasks.append((f"soil {tname(lon, lat)}", fetch_soil, (ext, ps), list(ps.values())))
    return tasks


# ---------- вектори ----------

def _row(g, cls, name, tags):
    import shapely
    b = g.bounds
    return json.dumps({"g": shapely.to_wkb(g, hex=True), "minx": b[0], "miny": b[1], "maxx": b[2], "maxy": b[3], "class": cls,
                       "name": name, "tags": json.dumps(tags, ensure_ascii=False) if tags else None}, ensure_ascii=False) + "\n"


def ndjson_to_parquet(tmp, path):
    """NDJSON із _row → Parquet за схемою geo/layers/vector.py, відсортований за (floor(minx), floor(miny))."""
    import duckdb
    con = duckdb.connect()
    con.execute(f"""copy (select from_hex(g) as geom, minx, miny, maxx, maxy, "class", name, tags
                   from read_json('{tmp}', format='newline_delimited',
                     columns={{g:'varchar',minx:'double',miny:'double',maxx:'double',maxy:'double',"class":'varchar',name:'varchar',tags:'varchar'}})
                   order by floor(minx), floor(miny)) to '{path}.part' (format parquet, compression zstd, row_group_size 50000)""")
    os.replace(path + ".part", path)


def write_vector(path, rows):
    """rows: ітератор (shapely geom, class, name, tags dict | None) → Parquet."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    # shortcut: проміжний NDJSON, бо pyarrow/pandas немає у venv; на десятках мільйонів рядків — перейти на pyarrow
    with tempfile.NamedTemporaryFile("w", suffix=".ndjson", delete=False, dir=os.path.dirname(path)) as f:
        for g, cls, name, tags in rows:
            if g is not None and not g.is_empty:
                f.write(_row(g, cls, name, tags))
                n += 1
    try:
        ndjson_to_parquet(f.name, path)
    finally:
        os.unlink(f.name)
    return n


# OSM-теги → шар району (geo/layers/region.py): (ключ класу, дозволені значення | None = будь-яке, вид геометрії, теги)
OSM_RULES = {
    "roads": ([("highway", None)], "line",
              ("bridge", "tunnel", "ford", "surface", "width", "lanes", "tracktype", "smoothness", "layer", "service")),
    "rail": ([("railway", {"rail", "light_rail", "narrow_gauge"})], "line", ("usage", "gauge", "bridge", "tunnel", "service")),
    "power": ([("power", {"line", "minor_line"})], "line", ("voltage",)),
    "water": ([("waterway", {"river", "stream", "canal", "ditch", "drain"}), ("natural", {"water"}), ("landuse", {"reservoir"})],
              "any", ("intermittent", "seasonal", "width", "water", "bridge", "tunnel")),
    "landuse": ([("landuse", {"forest", "farmland", "meadow", "orchard", "vineyard", "residential", "industrial", "quarry"}),
                 ("natural", {"wood", "wetland", "scrub", "grassland", "heath"})], "area", ("leaf_type", "wetland", "crop")),
    "places": ([("place", {"city", "town", "village", "hamlet"})], "point", ("population",)),
}


def osm_classify(tags):
    """[(layer, class, name, tags-підмножина)] для тегів OSM-об'єкта (може бути кілька шарів)."""
    out = []
    for layer, (keys, _, keep) in OSM_RULES.items():
        for k, vals in keys:
            v = tags.get(k)
            if v and (vals is None or v in vals):
                t = {x: tags[x] for x in keep if x in tags}
                out.append((layer, v, tags.get("name:uk") or tags.get("name"), t))
                break
    return out


def from_geojson(src_dir, out, bbox):
    """Перетворює data/osm/{roads,water,places}.geojson (scripts/fetch_osm.py) у Parquet району."""
    from shapely.geometry import box, shape
    clip = box(*bbox)
    keys = {"roads": ("highway",), "water": ("waterway", "natural", "landuse"), "places": ("place",)}
    done = {}
    for layer, cls_keys in keys.items():
        p = os.path.join(src_dir, f"{layer}.geojson")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            feats = json.load(f)["features"]

        def rows():
            for ft in feats:
                pr = ft["properties"] or {}
                g = shape(ft["geometry"])
                if not g.intersects(clip):
                    continue
                cls = next((pr[k] for k in cls_keys if pr.get(k)), None)
                tags = {k: v for k, v in pr.items() if v is not None and k not in cls_keys and k not in ("name", "rel")}
                yield g, cls, pr.get("name"), tags

        n = write_vector(os.path.join(out, "osm", f"{layer}.parquet"), rows())
        done[layer] = n
        log(f"vector {layer}: {n} рядків")
    return done


OVERPASS = ("https://overpass-api.de/api/interpreter", "https://z.overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter")


def _overpass_query(bb):
    def rx(layer, key):
        vals = dict(OSM_RULES[layer][0])[key]
        return f'["{key}"]' if vals is None else f'["{key}"~"^({"|".join(sorted(vals))})$"]'
    parts = [f"way{rx('roads', 'highway')}", f"way{rx('rail', 'railway')}", f"way{rx('power', 'power')}",
             f"way{rx('water', 'waterway')}", f"node{rx('places', 'place')}"]
    for layer, key in (("water", "natural"), ("water", "landuse"), ("landuse", "landuse"), ("landuse", "natural")):
        parts += [f"way{rx(layer, key)}", f'rel{rx(layer, key)}["type"="multipolygon"]']
    return "[out:json][timeout:300];\n(\n" + "\n".join(f"  {p}({bb});" for p in parts) + "\n);\nout geom;"


def _overpass_geoms(e):
    """Геометрія елемента Overpass `out geom`: Point / LineString / Polygon / MultiPolygon."""
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import linemerge, polygonize, unary_union
    if e["type"] == "node":
        return Point(e["lon"], e["lat"])
    if e["type"] == "way":
        c = [(p["lon"], p["lat"]) for p in e.get("geometry") or [] if p]
        if len(c) < 2:
            return None
        return Polygon(c) if len(c) >= 4 and c[0] == c[-1] else LineString(c)
    rings = {"outer": [], "inner": []}
    for m in e.get("members", []):
        c = [(p["lon"], p["lat"]) for p in m.get("geometry") or [] if p]
        if m.get("type") == "way" and len(c) >= 2:
            rings["inner" if m.get("role") == "inner" else "outer"].append(LineString(c))
    if not rings["outer"]:
        return None
    outer = unary_union(list(polygonize(linemerge(rings["outer"]))))
    if rings["inner"]:
        outer = outer.difference(unary_union(list(polygonize(linemerge(rings["inner"])))))
    return None if outer.is_empty else outer


def fetch_osm_overpass(out, tiles, cell=0.5, workers=2):
    """OSM для тайлів через Overpass по клітинах `cell`°: сирі рядки клітини → osm/_cells/*.ndjson (відновлюване),
    потім злиття з дедуплікацією за id у osm/<layer>.parquet."""
    import httpx
    cdir = os.path.join(out, "osm", "_cells")
    os.makedirs(cdir, exist_ok=True)
    n = round(1 / cell)
    cells = [(lon + i * cell, lat + j * cell) for lon, lat in tiles for i in range(n) for j in range(n)]
    hdr = {"User-Agent": "Mozilla/5.0 (compatible; osm-fetch)", "Accept": "application/json"}

    def one(c):
        dst = os.path.join(cdir, f"{c[0]:.2f}_{c[1]:.2f}.ndjson")
        if os.path.exists(dst):
            return 0
        q = _overpass_query(f"{c[1]},{c[0]},{c[1] + cell},{c[0] + cell}")
        last = None
        for attempt in range(8):
            url = OVERPASS[attempt % len(OVERPASS)]
            try:
                r = httpx.post(url, data={"data": q}, timeout=400, headers=hdr)
                r.raise_for_status()
                els = r.json()["elements"]
                break
            except Exception as ex:
                last = ex
                time.sleep(15 * (attempt + 1))
        else:
            raise RuntimeError(f"Overpass: {last}")
        with open(dst + ".part", "w", encoding="utf-8") as f:
            for e in els:
                hits = osm_classify(e.get("tags") or {})
                if not hits:
                    continue
                g = _overpass_geoms(e)
                if g is None or g.is_empty:
                    continue
                for layer, cls, name, tags in hits:
                    kind = OSM_RULES[layer][1]
                    gg = g
                    if kind == "line" and g.geom_type == "Polygon":
                        gg = g.exterior  # закрита лінія (кільцева дорога, ЛЕП) лишається лінією
                    if kind == "area" and g.geom_type not in ("Polygon", "MultiPolygon"):
                        continue
                    if kind == "point" and g.geom_type != "Point":
                        continue
                    f.write(json.dumps({"layer": layer, "id": f"{e['type'][0]}{e['id']}"}, ensure_ascii=False)[:-1]
                            + ", " + _row(gg, cls, name, tags)[1:])
        os.replace(dst + ".part", dst)
        return len(els)

    t0, failed = time.time(), []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one, c): c for c in cells}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                k = fu.result()
                log(f"osm [{i}/{len(cells)}] {futs[fu]} елементів {k}, {time.time() - t0:.0f} с")
            except Exception as e:
                failed.append(futs[fu])
                log(f"osm [{i}/{len(cells)}] FAIL {futs[fu]}: {str(e)[:200]}")
    if failed:
        log(f"osm: збоїв {len(failed)} клітин — Parquet не зібрано, запустіть ще раз")
        return failed
    import duckdb
    con = duckdb.connect()
    src = os.path.join(cdir, "*.ndjson")
    cols = """{layer:'varchar',id:'varchar',g:'varchar',minx:'double',miny:'double',maxx:'double',maxy:'double',"class":'varchar',name:'varchar',tags:'varchar'}"""
    for layer in OSM_RULES:
        path = os.path.join(out, "osm", f"{layer}.parquet")
        con.execute(f"""copy (select from_hex(g) as geom, minx, miny, maxx, maxy, "class", name, tags
                       from read_json('{src}', format='newline_delimited', columns={cols}) where layer = '{layer}'
                       qualify row_number() over (partition by id) = 1  -- той самий об'єкт із сусідніх клітин
                       order by floor(minx), floor(miny)) to '{path}.part' (format parquet, compression zstd, row_group_size 50000)""")
        os.replace(path + ".part", path)
        log(f"osm {layer}: {con.execute(f"select count(*) from '{path}'").fetchone()[0]} рядків, {os.path.getsize(path) / 1e6:.1f} МБ")
    return []


def fetch_osm_pbf(out, tiles, pbf):
    """OSM із витягу .osm.pbf через pyosmium: об'єкти, що перетинають будь-який тайл 1°, → osm/<layer>.parquet."""
    import osmium
    import shapely
    from shapely.geometry import box
    from shapely.ops import unary_union
    clip = unary_union([box(x, y, x + 1, y + 1) for x, y in tiles])
    shapely.prepare(clip)
    keys = sorted({k for keys, _, _ in OSM_RULES.values() for k, _ in keys})
    wkb = osmium.geom.WKBFactory()
    os.makedirs(os.path.join(out, "osm"), exist_ok=True)
    files = {l: open(os.path.join(out, "osm", f"{l}.ndjson"), "w", encoding="utf-8") for l in OSM_RULES}
    t0, n_in, n_out = time.time(), 0, dict.fromkeys(OSM_RULES, 0)
    fp = (osmium.FileProcessor(pbf).with_locations().with_areas(osmium.filter.KeyFilter(*keys))
          .with_filter(osmium.filter.KeyFilter(*keys)))
    try:
        for o in fp:
            n_in += 1
            if n_in % 1_000_000 == 0:
                log(f"pbf: {n_in} об'єктів, {time.time() - t0:.0f} с, {n_out}")
            hits = osm_classify(dict(o.tags))
            if not hits:
                continue
            kind = "point" if o.is_node() else "line" if o.is_way() else "area" if o.is_area() else None
            if kind is None:
                continue
            g = None
            for layer, cls, name, tags in hits:
                want = OSM_RULES[layer][1]
                if layer == "water":  # лінії — waterway з ways, полігони — natural/landuse з areas
                    want = "line" if cls in dict(OSM_RULES["water"][0])["waterway"] else "area"
                if want != kind:
                    continue
                if g is None:
                    try:
                        g = shapely.from_wkb(wkb.create_point(o) if kind == "point" else
                                             wkb.create_linestring(o) if kind == "line" else wkb.create_multipolygon(o))
                    except Exception:  # бита геометрія в OSM (незамкнений мультиполігон, без координат) — пропуск
                        break
                    if not clip.intersects(g):
                        break
                files[layer].write(_row(g, cls, name, tags))
                n_out[layer] += 1
    finally:
        for f in files.values():
            f.close()
    log(f"pbf прочитано за {time.time() - t0:.0f} с: {n_out}")
    for layer, f in files.items():
        path = os.path.join(out, "osm", f"{layer}.parquet")
        ndjson_to_parquet(f.name, path)
        os.unlink(f.name)
        log(f"osm {layer}: {n_out[layer]} рядків, {os.path.getsize(path) / 1e6:.1f} МБ")


# ---------- region.json ----------

def write_region_json(out, name, title, bbox, tiles, extra_vectors=None):
    p = os.path.join(out, "region.json")
    meta = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            meta = json.load(f)
    layers = meta.get("layers") or {}
    for n, (folder, *_, m) in RASTERS.items():
        if glob.glob(os.path.join(out, folder, "*.tif")):
            layers[n] = {"kind": "raster", "files": f"{folder}/*.tif", **m}
    for key, prop in SOILS.items():
        if glob.glob(os.path.join(out, "soil", f"{prop}_*.tif")):
            layers[key] = {"kind": "raster", "files": f"soil/{prop}_*.tif", **SOIL_META}
    for v in glob.glob(os.path.join(out, "osm", "*.parquet")):
        n = os.path.basename(v)[:-8]
        if extra_vectors or n not in layers:  # нові параметри OSM оновлюють підпис, інакше лишається старий
            layers[n] = {"kind": "vector", "files": f"osm/{n}.parquet", **OSM_META, **(extra_vectors or {})}
    meta.update({"name": name, "title": title or meta.get("title") or name, "bbox": list(bbox),
                 "tiles": [list(t) for t in sorted(tiles)], "layers": layers})
    with open(p, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--title")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--tiles", nargs="+", help="SW-кути тайлів 1°: LON,LAT ...")
    g.add_argument("--bbox", help="lon_min,lat_min,lon_max,lat_max")
    ap.add_argument("--layers", default=",".join(ALL_LAYERS), help=f"з {','.join(ALL_LAYERS)}")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--from-geojson", help="тека з roads/water/places.geojson для векторних шарів")
    ap.add_argument("--osm-year", default=None, help="рік знімка OSM для region.json")
    ap.add_argument("--pbf", help="витяг .osm.pbf для --osm pbf")
    ap.add_argument("--osm-source", default=None, help="підпис джерела OSM для region.json")
    ap.add_argument("--osm", choices=["overpass", "pbf"], help="зібрати вектори OSM для тайлів (roads, rail, power, water, landuse, places)")
    a = ap.parse_args()

    if a.tiles:
        tiles = sorted({tuple(int(v) for v in t.split(",")) for t in a.tiles})
        bbox = (min(t[0] for t in tiles), min(t[1] for t in tiles), max(t[0] for t in tiles) + 1, max(t[1] for t in tiles) + 1)
    else:
        bbox = tuple(float(v) for v in a.bbox.split(","))
        assert bbox[0] < bbox[2] and bbox[1] < bbox[3], "bbox: lon_min,lat_min,lon_max,lat_max"
        tiles = [(x, y) for x in range(math.floor(bbox[0]), math.ceil(bbox[2])) for y in range(math.floor(bbox[1]), math.ceil(bbox[3]))]
    layers = [s.strip() for s in a.layers.split(",") if s.strip()]
    bad = set(layers) - set(ALL_LAYERS)
    assert not bad, f"невідомі шари: {bad}"
    os.makedirs(a.out, exist_ok=True)

    tasks = raster_tasks(a.out, tiles, bbox, layers)
    log(f"{a.name}: тайлів {len(tiles)}, завдань {len(tasks)} (готові пропущено), потоків {a.workers}")
    t0, failed = time.time(), []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fn, *args): (desc, files) for desc, fn, args, files in tasks}
        for i, fu in enumerate(as_completed(futs), 1):
            desc, files = futs[fu]
            try:
                fu.result()
                mb = sum(os.path.getsize(p) for p in files if os.path.exists(p)) / 1e6
                log(f"[{i}/{len(tasks)}] ok {desc} {mb:.1f} МБ, {time.time() - t0:.0f} с")
            except Exception as e:  # джерело недоступне — пропускаємо, решта йде далі
                failed.append(desc)
                log(f"[{i}/{len(tasks)}] FAIL {desc}: {str(e)[:200]}")

    if a.from_geojson:
        from_geojson(a.from_geojson, a.out, bbox)
    if a.osm == "overpass":
        failed += [f"osm {c}" for c in fetch_osm_overpass(a.out, tiles)]
    elif a.osm == "pbf":
        fetch_osm_pbf(a.out, tiles, a.pbf)
    p = write_region_json(a.out, a.name, a.title, bbox, tiles, {k: v for k, v in (("year", a.osm_year), ("source", a.osm_source)) if v})
    log(f"готово за {time.time() - t0:.0f} с; {p}; збоїв {len(failed)}" + (f": {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
