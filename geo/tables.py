"""Великі точкові таблиці в DuckDB: рядки лишаються колонками, на карту йдуть агрегати, растр щільності або обмежена вибірка."""
import copy
import datetime as dt
import functools
import io
import math
import os
import re
import threading
from decimal import Decimal

import duckdb
import numpy as np
import shapely
from PIL import Image

_OPS = {"eq": "is not distinct from", "ne": "is distinct from", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}
_ALL_OPS = (*_OPS, "in", "between", "contains")
_AGGS = ("count", "sum", "avg", "min", "max")
_UNITS = ("hour", "day", "week", "month")
_INTERNAL = ("_lon", "_lat", "_rid")
# first coordinate pair of any GeoJSON geometry type, whatever the nesting depth
_RX = r'"coordinates"\s*:\s*[\[\s]*(-?[0-9.eE+-]+)\s*,\s*(-?[0-9.eE+-]+)'
_M_PER_DEG = 111_320.0
_NICE = [m * 10 ** e for e in range(2, 7) for m in (1, 2.5, 5)]  # 100 m … 5000 km
_NUM = re.compile(r"U?(TINY|SMALL|BIG|HUGE)INT|U?INTEGER|FLOAT|DOUBLE|DECIMAL(\(.*\))?")
_TIME = re.compile(r"TIMESTAMP[ \w]*|DATE")


def _kind(typ):
    return "time" if _TIME.fullmatch(typ) else "num" if _NUM.fullmatch(typ) else "str"


def _js(v):
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    return str(v)


def _png(rgba):
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, "PNG")  # HxWx4 uint8 is read as RGBA
    return buf.getvalue()


def _locked(f):
    # one DuckDB connection and the shared _sel view are not safe under FastAPI's thread pool
    @functools.wraps(f)
    def g(self, *a, **k):
        with self._lock:
            return f(self, *a, **k)
    return g


class Tables:
    def __init__(self):
        self.con = duckdb.connect()
        self.con.execute("set autoinstall_known_extensions=false")
        self.con.execute("set autoload_known_extensions=false")
        self._lock = threading.RLock()
        self._t = {}

    # ---- helpers
    def _q(self, sql, params=()):
        try:
            return self.con.execute(sql, list(params))
        except duckdb.Error as e:
            raise ValueError(f"помилка запиту до даних: {e}") from None

    def _meta(self, name):
        if name not in self._t:
            raise ValueError(f"набір даних «{name}» не завантажено; відомі: {', '.join(self._t) or '—'}")
        return self._t[name]

    def _col(self, m, col):
        if col not in m["cols"]:
            raise ValueError(f"стовпця «{col}» немає в наборі «{m['name']}»; доступні: {', '.join(m['cols'])}")
        return '"' + col.replace('"', '""') + '"'

    def _time(self, m):
        if not m["time"]:
            raise ValueError(f"у наборі «{m['name']}» немає часового стовпця")
        return self._col(m, m["time"])

    def _cond(self, m, where, time_from, time_to, zone):
        sql, params = ["true"], []
        for w in where or []:
            if not isinstance(w, dict):
                raise ValueError("умова where має бути об'єктом {column, op, value}")
            c, op, v = self._col(m, w.get("column")), w.get("op", "eq"), w.get("value")
            typ = m["cols"][w["column"]]
            if op in _OPS:
                sql.append(f"{c} {_OPS[op]} cast(? as {typ})")
                params.append(v)
            elif op == "in":
                sql.append(f"{c} in (select unnest(cast(? as {typ}[])))")
                params.append(list(v) if isinstance(v, (list, tuple, set)) else [v])
            elif op == "between":
                if not isinstance(v, (list, tuple)) or len(v) != 2:
                    raise ValueError("операція between потребує value = [від, до]")
                sql.append(f"{c} between cast(? as {typ}) and cast(? as {typ})")
                params += list(v)
            elif op == "contains":
                sql.append(f"contains(lower(cast({c} as varchar)), lower(?))")
                params.append(str(v))
            else:
                raise ValueError(f"невідома операція «{op}»; доступні: {', '.join(_ALL_OPS)}")
        for v, op in ((time_from, ">="), (time_to, "<=")):
            if v in (None, ""):
                continue
            t = self._time(m)
            if op == "<=" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
                sql.append(f"{t} < cast(? as date) + interval 1 day")  # a date-only upper bound means the whole day
            else:
                sql.append(f"{t} {op} cast(? as timestamp)")
            params.append(str(v))
        if zone is not None:
            w, s, e, n = zone.bounds
            sql.append("_lon between ? and ? and _lat between ? and ?")
            params += [w, e, s, n]
        return " and ".join(sql), params

    def _scope(self, name, where, time_from, time_to, zone, geo=False):
        """-> (meta, 'from "t" where …', params); with a zone the exact match set is registered as _sel."""
        m = self._meta(name)
        cond, params = self._cond(m, where, time_from, time_to, zone)
        if geo:
            cond += " and _lon is not null and _lat is not null"
        src = f'from "{name}" where {cond}'
        if zone is not None:
            r = self._q(f"select _rid, _lon, _lat {src}", params).fetchnumpy()
            shapely.prepare(zone)
            self.con.register("_sel", {"_rid": r["_rid"][shapely.contains_xy(zone, r["_lon"], r["_lat"])]})
            src, params = f'from "{name}" where _rid in (select _rid from _sel)', []
        return m, src, params

    def _value(self, m, agg, measure):
        if agg not in _AGGS:
            raise ValueError(f"невідома агрегація «{agg}»; доступні: {', '.join(_AGGS)}")
        if agg == "count":
            return "count(*)"
        if not measure:
            raise ValueError(f"для агрегації «{agg}» потрібен стовпець measure")
        return f"{agg}({self._col(m, measure)})"

    # ---- loading
    @_locked
    def load(self, path, name=None, lon=None, lat=None, geometry=None, time=None) -> dict:
        path = os.path.abspath(os.path.expanduser(str(path)))
        if not os.path.isfile(path):
            raise ValueError(f"файл не знайдено: {path}")
        reader = {".parquet": "read_parquet", ".csv": "read_csv"}.get(os.path.splitext(path)[1].lower())
        if not reader:
            raise ValueError("підтримуються лише файли .parquet і .csv")
        if name is None:
            name = re.sub(r"[^a-z0-9_]+", "_", os.path.splitext(os.path.basename(path))[0].lower()).strip("_") or "data"
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError("назва набору даних може містити лише латинські літери, цифри та _")
        cols = {d[0]: str(d[1]) for d in self._q(f"select * from {reader}(?) limit 0", [path]).description}
        m = {"name": name, "path": path, "cols": cols, "time": None, "geom": None, "warnings": []}

        low = {c.lower(): c for c in cols}
        pick = lambda names: next((low[n] for n in names if n in low), None)
        if not (lon or lat or geometry):
            lon, lat = pick(("lon", "lng", "longitude", "x")), pick(("lat", "latitude", "y"))
            if not (lon and lat):
                lon = lat = None
                geometry = pick(("geometry", "geom"))
        wkb = None
        if lon or lat:
            if not (lon and lat):
                raise ValueError("потрібно вказати обидва стовпці: lon і lat")
            xy = [f"try_cast({self._col(m, c)} as double)" for c in (lon, lat)]
        elif geometry:
            g, typ = self._col(m, geometry), cols[geometry]
            m["geom"] = geometry
            if typ in ("VARCHAR", "JSON"):
                xy = [f"try_cast(regexp_extract({g}, '{_RX}', {i}) as double)" for i in (1, 2)]
            elif typ.startswith(("BLOB", "WKB", "GEOMETRY")):
                wkb = f"ST_AsWKB({g})" if typ.startswith("GEOMETRY") else g
                xy = ["cast(null as double)"] * 2
            else:
                raise ValueError(f"стовпець геометрії «{geometry}» має непідтримуваний тип {typ}")
        else:
            raise ValueError("не знайдено геометрію: вкажіть стовпці lon і lat або geometry (GeoJSON-текст чи WKB); "
                             f"стовпці файлу: {', '.join(cols)}")
        if time:
            self._col(m, time)
            if _kind(cols[time]) != "time":
                raise ValueError(f"стовпець «{time}» не є часовим (тип {cols[time]})")
            m["time"] = time
        else:
            m["time"] = next((c for c, t in cols.items() if _kind(t) == "time"), None)

        t = f'"{name}"'
        self._q(f"create or replace table {t} as select *, {xy[0]} as _lon, {xy[1]} as _lat, "
                f"row_number() over () - 1 as _rid from {reader}(?)", [path])
        if wkb:
            rows = self._q(f"select _rid, {wkb} from {t} where {g} is not null").fetchall()
            geoms = shapely.from_wkb([bytes(r[1]) for r in rows], on_invalid="ignore")
            pts = shapely.centroid(geoms)
            self.con.register("_c", {"rid": np.array([r[0] for r in rows], dtype=np.int64),
                                     "lon": shapely.get_x(pts), "lat": shapely.get_y(pts)})
            self._q(f"update {t} set _lon = c.lon, _lat = c.lat from _c c where _rid = c.rid and not isnan(c.lon)")
            other = int((shapely.get_type_id(geoms) > 0).sum())
            if other:
                m["warnings"].append(f"{other} геометрій не є точками — взято центроїд")
        elif geometry:
            other = self._q(f"""select count(*) from {t} where _lon is not null and not regexp_matches({g}, '"type"\\s*:\\s*"Point"')""").fetchone()[0]
            if other:
                m["warnings"].append(f"{other} геометрій не є точками — взято першу координату")
        self._t[name] = m
        m["card"] = self._card(m)
        return self.card(name)

    def _card(self, m):
        t = f'"{m["name"]}"'
        rows, located, w, s, e, n = self._q(
            f"select count(*), count(_lon + _lat), min(_lon), min(_lat), max(_lon), max(_lat) from {t}").fetchone()
        if located < rows:
            m["warnings"].append(f"{rows - located} рядків без координат")
        vis = [c for c in m["cols"] if c != m["geom"]]
        parts = []
        for c in vis:
            q = self._col(m, c)
            mm = [f"min({q})", f"max({q})"] if _kind(m["cols"][c]) != "str" else ["null", "null"]
            parts += [f"count(distinct {q})", f"count(*) - count({q})"] + mm
        st = self._q(f"select {', '.join(parts)} from {t}").fetchone() if vis else ()
        columns, time_range = [], None
        for i, c in enumerate(vis):
            distinct, nulls, lo, hi = st[4 * i:4 * i + 4]
            typ, q = m["cols"][c], self._col(m, c)
            kind = _kind(typ)
            role = ("time" if kind == "time" else "measure" if kind == "num" else
                    "category" if distinct <= 50 else "id" if distinct == rows else "text")
            col = {"name": c, "type": typ, "role": role, "distinct": distinct, "nulls": nulls}
            if kind != "str":
                col["min"], col["max"] = _js(lo), _js(hi)
            if distinct <= 50:
                top = self._q(f"select {q}, count(*) from {t} where {q} is not null group by 1 order by 2 desc, 1 limit 8")
                col["top_values"] = [[_js(v), k] for v, k in top.fetchall()]
            if c == m["time"] and lo is not None:
                time_range = [_js(lo), _js(hi)]
            columns.append(col)
        return {"name": m["name"], "path": m["path"], "rows": rows,
                "bbox": [w, s, e, n] if located else None, "time_column": m["time"], "time_range": time_range,
                "warnings": m["warnings"], "columns": columns}

    def names(self) -> list:
        return list(self._t)

    def has(self, name) -> bool:
        return name in self._t

    def card(self, name) -> dict:
        return copy.deepcopy(self._meta(name)["card"])

    # ---- queries
    @_locked
    def count(self, name, where=None, time_from=None, time_to=None, zone=None) -> int:
        _, src, p = self._scope(name, where, time_from, time_to, zone)
        return self._q(f"select count(*) {src}", p).fetchone()[0]

    @_locked
    def aggregate(self, name, by, measure=None, agg="count", where=None, time_from=None, time_to=None, zone=None, limit=50) -> dict:
        m, src, p = self._scope(name, where, time_from, time_to, zone)
        by = [by] if isinstance(by, str) else list(by or [])
        keys, time_keys, other_keys = [], [], []
        for i, b in enumerate(by):
            if str(b).startswith("time:"):
                if b[5:] not in _UNITS:
                    raise ValueError(f"невідомий крок часу «{b}»; доступні: {', '.join('time:' + u for u in _UNITS)}")
                keys.append(f"date_trunc('{b[5:]}', {self._time(m)}) as _k{i}")
                time_keys.append(f"_k{i}")
            else:
                keys.append(f"{self._col(m, b)} as _k{i}")
                other_keys.append(f"_k{i}")
        value = self._value(m, agg, measure)
        order = ", ".join(time_keys + ["_v desc nulls last"] + other_keys)
        res = self._q(f"select *, count(*) over () as _g, sum(_n) over () as _t from "
                      f"(select {', '.join(keys + [f'{value} as _v', 'count(*) as _n'])} {src} group by all) "
                      f"order by {order} limit ?", p + [int(limit)]).fetchall()
        k = len(by) + 1
        return {"columns": by + ["value"], "rows": [[_js(v) for v in r[:k]] for r in res],
                "total_groups": res[0][-2] if res else 0, "truncated": bool(res) and res[0][-2] > len(res),
                "count": int(res[0][-1]) if res else 0}

    @_locked
    def points(self, name, where=None, time_from=None, time_to=None, zone=None, limit=5000, columns=None) -> dict:
        m, src, p = self._scope(name, where, time_from, time_to, zone, geo=True)
        cols = list(dict.fromkeys(columns or []))
        sel = ", ".join(["_lon", "_lat"] + [self._col(m, c) for c in cols])
        n = self._q(f"select count(*) {src}", p).fetchone()[0]
        k = max(1, math.ceil(n / max(1, int(limit))))
        # every k-th row by _rid: the same filter always gives the same sample
        res = self._q(f"select * exclude (_rid, _i) from (select {sel}, _rid, row_number() over (order by _rid) as _i {src}) "
                      f"where (_i - 1) % ? = 0 order by _rid", p + [k]).fetchall()
        return {"n_total": n, "lon": np.array([r[0] for r in res], dtype=float), "lat": np.array([r[1] for r in res], dtype=float),
                "rows": [dict(zip(cols, map(_js, r[2:]))) for r in res]}

    @_locked
    def grid(self, name, cell_m=None, measure=None, agg="count", where=None, time_from=None, time_to=None, zone=None, max_cells=4000) -> dict:
        m, src, p = self._scope(name, where, time_from, time_to, zone, geo=True)
        value = self._value(m, agg, measure)
        if cell_m is not None and not cell_m > 0:
            raise ValueError("cell_m має бути додатним числом метрів")
        n, lat0 = self._q(f"select count(*), avg(_lat) {src}", p).fetchone()
        if not n:
            return {"cell_m": float(cell_m or _NICE[0]), "cells": [], "n": 0, "max": 0.0}
        ij = "cast(floor(_lon / ?) as bigint) as _i, cast(floor(_lat / ?) as bigint) as _j"
        # an explicit cell_m that would exceed max_cells is bumped to the next nice size instead of flooding the map
        for size in ([float(cell_m)] + [s for s in _NICE if s > cell_m] if cell_m else _NICE):
            dy = size / _M_PER_DEG
            dx = dy / max(math.cos(math.radians(lat0)), 0.01)
            if self._q(f"select count(*) from (select distinct {ij} {src})", [dx, dy] + p).fetchone()[0] <= max_cells:
                break
        res = self._q(f"select {ij}, cast({value} as double), count(*) {src} group by 1, 2", [dx, dy] + p).fetchall()
        cells = [{"bounds": [i * dx, j * dy, (i + 1) * dx, (j + 1) * dy], "value": v, "count": c} for i, j, v, c in res]
        return {"cell_m": float(size), "cells": cells, "n": n, "max": max((c["value"] for c in cells if c["value"] is not None), default=0.0)}

    @_locked
    def density_png(self, name, where=None, time_from=None, time_to=None, zone=None, width=1024) -> dict:
        _, src, p = self._scope(name, where, time_from, time_to, zone, geo=True)
        r = self._q(f"select _lon, _lat {src}", p).fetchnumpy()
        lon, lat = np.asarray(r["_lon"], float), np.asarray(r["_lat"], float)
        if not len(lon):
            return {"png": _png(np.zeros((1, 1, 4), np.uint8)), "bounds": None, "n": 0, "max": 0}
        w, e, s, n = float(lon.min()), float(lon.max()), float(lat.min()), float(lat.max())
        px, py = max((e - w) * 0.02, 1e-4), max((n - s) * 0.02, 1e-4)  # the floor keeps a single point drawable
        w, e, s, n = w - px, e + px, s - py, n + py
        width = max(16, min(int(width), 4096))
        aspect = (n - s) / ((e - w) * max(math.cos(math.radians((s + n) / 2)), 0.01))
        height = max(1, min(round(width * aspect), 4 * width))
        h = np.histogram2d(lat, lon, bins=[height, width], range=[[s, n], [w, e]])[0][::-1]  # north-up
        t = np.log1p(h) / np.log1p(h.max())
        rgba = np.zeros((height, width, 4), np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = np.round(235 * (1 - t))  # yellow -> red
        rgba[..., 3] = np.where(h > 0, 110 + 145 * t, 0)
        return {"png": _png(rgba), "bounds": [w, s, e, n], "n": int(len(lon)), "max": int(h.max())}
