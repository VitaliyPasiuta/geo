"""Векторні шари району (OSM) у Parquet; вибірка за рамкою через DuckDB без розширень.

Схема кожного файлу шару (roads, rail, power, water, landuse, buildings, places):
  geom  BLOB     WKB, EPSG:4326
  minx, miny, maxx, maxy  DOUBLE   рамка геометрії (для фільтра)
  class VARCHAR  основний тег: highway=*, railway=*, power=*, waterway=* / natural=water / landuse=* / building / place=*
  name  VARCHAR  name:uk або name, NULL якщо немає
  tags  VARCHAR  JSON обраних тегів: bridge, tunnel, ford, surface, width, lanes, tracktype, smoothness, layer,
                 intermittent, seasonal, voltage, gauge, usage, service, wetland, leaf_type, crop ...
Файли відсортовані за (floor(minx), floor(miny)), щоб DuckDB відкидав групи рядків за статистикою.
"""
from __future__ import annotations
import json
import threading
import duckdb
import shapely
from .region import Region

_LOCK = threading.Lock()
_CON = None
MAX_FEATURES = 200_000


def _con():
    global _CON
    if _CON is None:
        _CON = duckdb.connect()
    return _CON


def query(region: Region, layer: str, bbox=None, geom=None, where_sql: str | None = None, params: list | None = None,
          limit: int = MAX_FEATURES) -> list[tuple]:
    """[(shapely geometry, props)] — props: class, name + розібрані tags. geom → точний фільтр intersects.
    where_sql — умова над колонками class/name/tags (лише з коду модуля, не з тексту моделі), params — її параметри."""
    region.spec(layer)
    if geom is not None and bbox is None:
        bbox = geom.bounds
    # why: file_row_number + індекс файлу — стабільне посилання на об'єкт («roads:1234»), не залежне від порядку пошуку
    sql = f"select geom, class, name, tags, file_row_number, filename from read_parquet(?, file_row_number=true, filename=true) where true"
    args: list = [region.files(layer)]
    if bbox is not None:
        sql += " and maxx >= ? and minx <= ? and maxy >= ? and miny <= ?"
        args += [bbox[0], bbox[2], bbox[1], bbox[3]]
    if where_sql:
        sql += f" and ({where_sql})"
        args += list(params or [])
    sql += f" limit {int(limit)}"
    with _LOCK:
        rows = _con().execute(sql, args).fetchall()
    if not rows:
        return []
    geoms = shapely.from_wkb([r[0] for r in rows])
    keep = shapely.intersects(geoms, geom) if geom is not None else [True] * len(rows)
    out = []
    for g, r, k in zip(geoms, rows, keep):
        if k:
            props = {"class": r[1], "name": r[2]}
            if r[3]:
                props.update(json.loads(r[3]))
            props["_ref"] = feature_ref(region, layer, r[5], r[4])
            out.append((g, props))
    return out


def feature_ref(region: Region, layer: str, filename: str, row: int) -> str:
    """«roads:1234» (один файл шару) або «roads:2.1234» (кілька файлів: номер файлу в region.files)."""
    files = region.files(layer)
    return f"{layer}:{row}" if len(files) == 1 else f"{layer}:{files.index(filename)}.{row}"


def get(region: Region, ref: str):
    """(геометрія, props) об'єкта шару за посиланням feature_ref; KeyError, якщо такого немає."""
    layer, _, rest = ref.partition(":")
    region.spec(layer)
    files = region.files(layer)
    fi, _, row = rest.rpartition(".")
    path = files[int(fi)] if fi else files[0]
    with _LOCK:
        r = _con().execute("select geom, class, name, tags from read_parquet(?, file_row_number=true) where file_row_number = ?",
                           [path, int(row)]).fetchone()
    if r is None:
        raise KeyError(f"об'єкт шару {ref} не знайдено")
    props = {"class": r[1], "name": r[2], **(json.loads(r[3]) if r[3] else {}), "_ref": ref}
    return shapely.from_wkb(r[0]), props


def count(region: Region, layer: str, bbox) -> int:
    region.spec(layer)
    with _LOCK:
        return _con().execute("select count(*) from read_parquet(?) where maxx >= ? and minx <= ? and maxy >= ? and miny <= ?",
                              [region.files(layer), bbox[0], bbox[2], bbox[1], bbox[3]]).fetchone()[0]


_ATTRS: dict = {}
_ATTRS_SQL = """with s as (select class, tags::json j from read_parquet(?) using sample reservoir(20000 rows)),
kv as (select 'class' k, class v from s
       union all select k, j->>k v from (select j, unnest(json_keys(j)) k from s where j is not null))
select k, v, count(*) c from kv where v is not null and v <> '' group by k, v order by c desc, v"""


def attributes(region: Region, layer: str, top: int = 5) -> dict:
    """{атрибут: до top найчастіших значень} шару (class і теги з tags), за вибіркою 20 000 рядків; кеш на файли шару."""
    files = tuple(region.files(layer))
    if files not in _ATTRS:
        with _LOCK:
            rows = _con().execute(_ATTRS_SQL, [list(files)]).fetchall()
        out: dict = {}
        for k, v, _ in rows:   # рядки вже за спаданням частоти — порядок ключів теж за частотою
            vals = out.setdefault(k, [])
            if len(vals) < top:
                vals.append(v)
        _ATTRS[files] = out
    return _ATTRS[files]
