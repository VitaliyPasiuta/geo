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
_UNITS = ("hour", "day", "week", "month", "dow", "hourofday")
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


def _pad(w, s, e, n) -> list:
    """Рамка растра щільності довкола точок: 2 % запасу з кожного боку."""
    px, py = max((e - w) * 0.02, 1e-4), max((n - s) * 0.02, 1e-4)  # the floor keeps a single point drawable
    return [w - px, s - py, e + px, n + py]


def _sql_path(path) -> str:
    return str(path).replace("'", "''")   # COPY TO не приймає параметр замість шляху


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
        self.con.execute("set TimeZone='UTC'")  # time buckets must not depend on the machine's zone
        self._lock = threading.RLock()
        self._t = {}
        self._gen = 0   # лічильник завантажень: набір із тією самою назвою після нового load — уже інші дані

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

    def _local(self, m, tz):
        """Вираз часу набору в поясі tz (дані зберігаються в UTC без поясу)."""
        t = self._time(m)
        if tz in (None, "", "UTC") or m["cols"][m["time"]] == "DATE":
            return t
        self._check_tz(tz)
        # timezone('UTC', naive) -> timestamptz; timezone(zone, timestamptz) -> naive local wall time
        return f"timezone('{tz}', timezone('UTC', cast({t} as timestamp)))"

    def _check_tz(self, tz):
        if not self._q("select count(*) from pg_timezone_names() where name = ?", [str(tz)]).fetchone()[0]:
            raise ValueError(f"невідомий часовий пояс «{tz}»; потрібна назва IANA, напр. Europe/Kyiv або UTC "
                             "(зсув на кшталт +02:00 не підтримується — для нього Etc/GMT-2)")

    def _bound(self, tz, v, whole_day=False):
        """Межа часу → вираз у UTC без поясу (так зберігаються дані): рядок із зсувом (Z, +02:00) — за зсувом,
        інакше — як місцевий час у поясі tz; whole_day — дата як кінець доби."""
        if re.search(r"(Z|[+-]\d{2}:?\d{2})$", str(v)) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
            return "timezone('UTC', cast(? as timestamptz))"
        local = "cast(? as date) + interval 1 day" if whole_day else "cast(? as timestamp)"
        if tz in (None, "", "UTC"):
            return local
        self._check_tz(tz)
        return f"timezone('UTC', timezone('{tz}', {local}))"

    @staticmethod
    def _tick(m) -> int:
        """Крок типу часового стовпця в мікросекундах: дрібніших за нього значень у стовпці немає."""
        return {"DATE": 86_400_000_000, "TIMESTAMP_S": 1_000_000, "TIMESTAMP_MS": 1000}.get(m["cols"].get(m["time"]), 1)

    @_locked
    def window_s(self, name, time_from=None, time_to=None, tz=None) -> list:
        """Вікно часу фільтра → піввідкрите [від, до) у секундах епохи UTC (None — межі немає). time_to у фільтрі — включно,
        тож «до» — наступний за ним крок типу стовпця (мікросекунда; для дати — наступна північ); дата в time_to — кінець цієї доби.
        Ціла секунда — int; дробове число лише там, де межа справді не на цілій секунді."""
        m = self._meta(name)
        if m["time"] and m["cols"][m["time"]] == "DATE":
            tz = None
        tick, out = self._tick(m), []
        for v, end in ((time_from, False), (time_to, True)):
            if v in (None, ""):
                out.append(None)
                continue
            day = end and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v))
            us = self._q(f"select epoch_us({self._bound(tz, v, whole_day=bool(day))})", [str(v)]).fetchone()[0]
            if end and not day:   # why: «t <= межа» на сітці кроку — те саме, що «t < межа, опущена до кроку, + крок»
                us = us // tick * tick + tick
            out.append(us // 1_000_000 if us % 1_000_000 == 0 else us / 1e6)
        return out

    def span(self, name, t0=None, t1=None) -> list:
        """Піввідкрите вікно [t0, t1) у секундах епохи UTC → умови where за часовим стовпцем набору (None — межі немає)."""
        m = self._meta(name)
        self._time(m)
        # why: where зводить значення до типу стовпця з округленням (дата, цілі секунди); межа, піднята до кроку типу,
        # відбирає ті самі рядки, що й точна, для обох кінців вікна
        tick, out = self._tick(m), []
        for v, op in ((t0, "ge"), (t1, "lt")):
            if v is None:
                continue
            try:
                at = dt.datetime(1970, 1, 1) + dt.timedelta(microseconds=-(-round(float(v) * 1e6) // tick) * tick)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"межа вікна часу має бути числом секунд епохи UTC, а не {v!r}") from None
            out.append({"column": m["time"], "op": op, "value": at.isoformat()})
        return out

    @_locked
    def wall_s(self, name, wall, tz=None) -> float:
        """Місцевий час wall у поясі tz → секунди епохи UTC. Година, що повторюється, коли годинник переводять назад, —
        її перша поява: так кошик із цією міткою починається там, де починаються його рядки."""
        m = self._meta(name)
        if tz in (None, "", "UTC") or (m["time"] and m["cols"][m["time"]] == "DATE"):
            return float(self._q("select epoch(cast(? as timestamp))", [str(wall)]).fetchone()[0])
        self._check_tz(tz)
        # why: timezone() gives a repeated wall hour one of its two instants; the hour before it plus an hour is the other.
        # A candidate that does not read back as the same wall time (the hour after a spring gap) is not an instant of it.
        # A wall time inside the gap has no instant at all: timezone() reads it shifted by the gap (03:00 as 04:00), which is the fallback.
        return float(self._q(f"select epoch(coalesce(min(u) filter (where timezone('{tz}', u) = w), min(timezone('{tz}', w)))) "
                             f"from (select w, unnest([timezone('{tz}', w), timezone('{tz}', w - interval 1 hour) + interval 1 hour]) as u "
                             "from (select cast(? as timestamp) as w))", [str(wall)]).fetchone()[0])

    def _cond(self, m, where, time_from, time_to, zone, tz=None):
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
            if m["cols"][m["time"]] == "DATE":
                tz = None   # дата не має години — пояс до неї не застосовується
            if op == "<=" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(v)):
                sql.append(f"{t} < {self._bound(tz, v, whole_day=True)}")  # a date-only upper bound means the whole day
            else:
                sql.append(f"{t} {op} {self._bound(tz, v)}")
            params.append(str(v))
        if zone is not None:
            w, s, e, n = zone.bounds
            sql.append("_lon between ? and ? and _lat between ? and ?")
            params += [w, e, s, n]
        return " and ".join(sql), params

    def _scope(self, name, where, time_from, time_to, zone, geo=False, extra=None, tz=None):
        """-> (meta, 'from … where …', params); with a zone the exact match set is registered as _sel.
        extra — {мітка: fn(lon, lat) -> масив}: обчислювані колонки (просторові ключі) для рядків, що пройшли фільтр;
        рядок, де будь-яка з них порожня (None / NaN), відкидається."""
        m = self._meta(name)
        cond, params = self._cond(m, where, time_from, time_to, zone, tz)
        if geo or extra:
            cond += " and _lon is not null and _lat is not null"
        src = f'from "{name}" where {cond}'
        if zone is not None:
            r = self._q(f"select _rid, _lon, _lat {src}", params).fetchnumpy()
            shapely.prepare(zone)
            self.con.register("_sel", {"_rid": r["_rid"][shapely.contains_xy(zone, r["_lon"], r["_lat"])]})
            src, params = f'from "{name}" where _rid in (select _rid from _sel)', []
        if extra:
            clash = [k for k in extra if k in m["cols"] or k.startswith("_")]
            if clash:
                raise ValueError(f"назви обчислюваних колонок {clash} збігаються з колонками набору «{name}»")
            r = self._q(f"select _rid, _lon, _lat {src}", params).fetchnumpy()
            lon, lat = np.asarray(r["_lon"], float), np.asarray(r["_lat"], float)
            cols = {"_rid": np.asarray(r["_rid"])}
            keep = np.ones(len(lon), bool)
            for k, fn in extra.items():
                v = np.asarray(fn(lon, lat))
                if v.shape != lon.shape:
                    raise ValueError(f"обчислювана колонка «{k}» дала {v.shape} значень на {lon.shape} рядків")
                keep &= ~(np.isnan(v) if v.dtype.kind == "f" else np.array([x is None for x in v], bool))
                cols[k] = v
            self.con.register("_x", {k: v[keep] for k, v in cols.items()})
            m = {**m, "cols": {**m["cols"], **{c: t for c, t, *_ in self._q("describe _x").fetchall() if c in extra}}}
            src, params = f'from "{name}" join _x using (_rid)', []
        return m, src, params

    @_locked
    def values(self, name, columns, where=None, time_from=None, time_to=None, zone=None, extra=None, max_rows=2_000_000, tz=None) -> dict:
        """Колонки рядків (повністю, без проріджування) як масиви numpy: {колонка: масив, "lon", "lat"}; для обчислень у пам'яті.
        Час повертається як datetime64 (UTC). Понад max_rows — помилка, а не мовчазне обрізання."""
        m, src, p = self._scope(name, where, time_from, time_to, zone, extra=extra, tz=tz)
        n = self._q(f"select count(*) {src}", p).fetchone()[0]
        if n > max_rows:
            raise ValueError(f"у вибірці {n} рядків — більше за {max_rows}; звузьте зону, час або умови")
        sel = [f"{self._col(m, c)} as _c{i}" for i, c in enumerate(columns)] + ["_lon", "_lat"]
        # fetchnumpy masks NULLs and np.asarray would turn them into 0 / 1970-01-01 — such rows are dropped instead
        full = " and ".join([f"{self._col(m, c)} is not null" for c in columns] + ["_lon is not null", "_lat is not null"])
        r = self._q(f"select {', '.join(sel)} from (select * {src}) where {full} order by _rid", p).fetchnumpy()
        out = {c: np.asarray(r[f"_c{i}"]) for i, c in enumerate(columns)}
        lon = np.asarray(r["_lon"], float)
        return {**out, "lon": lon, "lat": np.asarray(r["_lat"], float), "n": int(len(lon)), "dropped": int(n - len(lon))}

    @_locked
    def add_points(self, name, lon, lat) -> dict:
        """Набір лише з координатами (тло: рівномірні точки зони) — далі працює як будь-який набір."""
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError("назва набору даних може містити лише латинські літери, цифри та _")
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        self.con.register("_p", {"_lon": lon, "_lat": lat, "_rid": np.arange(len(lon), dtype=np.int64)})
        self._q(f'create or replace table "{name}" as select * from _p')
        self.con.unregister("_p")
        self._gen += 1
        m = {"name": name, "path": None, "cols": {}, "time": None, "geom": None, "warnings": [], "gen": self._gen}
        self._t[name] = m
        m["card"] = self._card(m)
        return self.card(name)

    @_locked
    def drop(self, name) -> None:
        if self._t.pop(name, None) is not None:
            self._q(f'drop table if exists "{name}"')

    @_locked
    def write(self, name, path, columns=None, where=None, time_from=None, time_to=None, zone=None, extra=None,
              max_rows=5_000_000, tz=None) -> dict:
        """Рядки набору (з обчислюваними колонками extra) у файл .parquet або .csv — повністю, без проріджування."""
        fmt = {".parquet": "parquet", ".csv": "csv"}.get(os.path.splitext(str(path))[1].lower())
        if not fmt:
            raise ValueError("файл має закінчуватися на .parquet або .csv")
        m, src, p = self._scope(name, where, time_from, time_to, zone, extra=extra, tz=tz)
        cols = [self._col(m, c) for c in columns] if columns else (
            [self._col(m, c) for c in m["cols"]] + [f"_{c} as {c}" for c in ("lon", "lat") if c not in m["cols"]])   # без дубля lon_1
        n = self._q(f"select count(*) {src}", p).fetchone()[0]
        if n > max_rows:
            raise ValueError(f"у вибірці {n} рядків — більше за {max_rows}; звузьте зону, час або умови")
        self._q(f"copy (select {', '.join(cols)} {src} order by _rid) to '{_sql_path(path)}' (format {fmt})", p)
        return {"rows": int(n), "columns": [c.rsplit(" as ", 1)[-1].strip('"') for c in cols]}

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
            m["xy"] = (lon, lat)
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

        # TIMESTAMPTZ cannot be fetched into Python without pytz: store it as naive UTC
        tzc = [c for c, typ in cols.items() if typ == "TIMESTAMP WITH TIME ZONE"]
        utc = [f"timezone('UTC', {self._col(m, c)}) as {self._col(m, c)}" for c in tzc]
        star = f"* replace ({', '.join(utc)})" if utc else "*"
        for c in tzc:
            cols[c] = "TIMESTAMP"
        t = f'"{name}"'
        self._q(f"create or replace table {t} as select {star}, {xy[0]} as _lon, {xy[1]} as _lat, "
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
        self._gen += 1
        m["gen"] = self._gen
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
                "warnings": m["warnings"], "columns": columns, "object_id_candidates": self._id_candidates(m, columns, rows)}

    def _id_candidates(self, m, columns, rows):
        """Колонки, схожі на ідентифікатор об'єкта. Лише підказка: ніде не застосовується автоматично."""
        t = f'"{m["name"]}"'
        tm = self._col(m, m["time"]) if m["time"] else None
        order = f"{tm}, _rid" if tm else "_rid"
        step = f"sqrt(power(_lon - lag(_lon) over w, 2) + power(_lat - lag(_lat) over w, 2))"
        out = []
        xy = set(m.get("xy") or ())
        for col in [c for c in columns if c["role"] != "time" and c["name"] not in xy and 2 <= c["distinct"] <= rows / 2][:10]:
            q = self._col(m, col["name"])
            # d — mean step over all rows: a median of per-value medians is too noisy on small sets
            per = (f"select median(k), median(nt), sum(d) / sum(k - 1) from (select count(*) as k, "
                   f"{f'count(distinct {tm})' if tm else 'null'} as nt, sum(d) as d from "
                   f"(select _c, {tm + ', ' if tm else ''}{step} as d from {{src}} window w as (partition by _c order by {order})) group by _c)")
            k, nt, d = self._q(per.format(src=f"(select *, {q} as _c from {t} where {q} is not null)")).fetchone()
            if k is None or k < 2 or (tm and (nt or 0) < 2):
                continue
            # baseline: the same values shuffled over rows — a random category stays ≈ 1×, an object's own fixes are closer
            shuf = (f"(select r.*, s._c from (select *, row_number() over (order by _rid) as _n from {t} where {q} is not null) r "
                    f"join (select {q} as _c, row_number() over (order by hash(_rid)) as _n from {t} where {q} is not null) s using (_n))")
            base = self._q(per.format(src=shuf)).fetchone()[2]
            near = base is not None and d is not None
            if near and not (base > 0 and d < base * 0.75):
                continue
            reason = f"значення повторюються (медіана {k:g} рядків на значення)"
            reason += ", з'являються в різний час" if tm else ""
            reason += f", сусідні точки одного значення в {base / d:.0f}× ближчі, ніж за випадкового розподілу значень" if near and d > 0 else (
                ", точки одного значення збігаються" if near else "")
            out.append({"column": col["name"], "distinct": col["distinct"], "rows_per_value": float(k), "reason": reason})
        return out

    def names(self) -> list:
        return list(self._t)

    def has(self, name) -> bool:
        return name in self._t

    def gen(self, name):
        """Номер завантаження набору (None — не завантажено): змінився — під цією назвою вже інші дані."""
        return self._t.get(name, {}).get("gen")

    def card(self, name) -> dict:
        return copy.deepcopy(self._meta(name)["card"])

    # ---- queries
    @_locked
    def count(self, name, where=None, time_from=None, time_to=None, zone=None, tz=None) -> int:
        _, src, p = self._scope(name, where, time_from, time_to, zone, tz=tz)
        return self._q(f"select count(*) {src}", p).fetchone()[0]

    TIME_STEPS = (60, 300, 900, 3600, 10800, 21600, 86400, 604800, 2592000)   # кроки шкали часу, с
    TIME_BUCKETS_MAX = 4000   # more month buckets than this means stray dates centuries apart
    TIME_FENCE_PAD_S = 366 * 86400   # дати в межах року від основної маси рядків шкала не відтинає ніколи
    _CALENDAR = {86400: "day", 604800: "week", 2592000: "month"}              # ці кошики — календарні, а не кратні секундам

    @_locked
    def time_fence(self, name):
        """Період набору без поодиноких далеких дат (1970 чи 9999 рік замість порожнього значення) → [від, до] у секундах епохи
        UTC: найраніший і найпізніший час серед рядків, що лежать між 1-м і 99-м перцентилями часу, розсунутими на три їхні
        розмахи (щонайменше на TIME_FENCE_PAD_S); None — жодного значення часу. Рахується раз на завантаження набору."""
        m = self._meta(name)
        if "fence" not in m:
            pad = f"greatest(3 * (b - a), {self.TIME_FENCE_PAD_S})"
            lo, hi = self._q(f'with x as (select epoch(cast({self._time(m)} as timestamp)) as s from "{name}"), '
                             "q as (select quantile_cont(s, 0.01) as a, quantile_cont(s, 0.99) as b from x) "
                             f"select min(s), max(s) from x, q where s between a - {pad} and b + {pad}").fetchone()
            m["fence"] = None if lo is None else [lo, hi]
        return m["fence"]

    @_locked
    def timeline(self, filters, tz="UTC", bins=240) -> dict:
        """Одна шкала часу для кількох фільтрів [(name, where, zone), …] над періодом їхніх наборів (time_fence: без поодиноких
        далеких дат); час — секунди епохи UTC. Крок — найменший із TIME_STEPS, що дає не більше bins кошиків (місяць — навіть коли
        їх більше); з набором, де час — дата, крок не менший за добу. Доба, тиждень (з понеділка) й місяць починаються опівночі в
        поясі tz, тож справжня довжина кошика — різниця сусідніх меж.
        → {"step_s", "t": початки кошиків, "end": кінець останнього, "series": [{"count", "covered", "outside"} на кожен фільтр]};
        covered — 1, коли в кошику є рядки всього набору: 0 — прогалина в даних, а не нуль за фільтром; outside — рядків фільтра
        поза шкалою. Фільтр, який не вдалося порахувати, дає {"error"} замість ряду — решта шкали від нього не залежить."""
        self._check_tz(tz)
        names = list(dict.fromkeys(n for n, *_ in filters))
        # DATE — північ UTC: години в неї немає, пояс її не зсуває (так само у window_s)
        sec = {n: f"epoch(cast({self._time(self._meta(n))} as timestamp))" for n in names}
        spans = [f for f in map(self.time_fence, names) if f]
        if not spans:
            return {"step_s": None, "t": [], "end": None, "series": []}
        lo, hi = min(a for a, _ in spans), max(b for _, b in spans)
        # why: дата стоїть на півночі — у коротших за добу кошиках решта доби виглядала б прогалиною в даних
        dates = any(m["cols"][m["time"]] == "DATE" for m in map(self._meta, names))
        local = f"timezone('{tz}', to_timestamp(?))"                             # час на місцевому годиннику
        wl, wh = self._q(f"select epoch({local}), epoch({local})", [lo, hi]).fetchone()
        for step in [s for s in self.TIME_STEPS if s >= 86400 or not dates]:
            unit = self._CALENDAR.get(step)
            start = f"date_trunc('{unit or 'day'}', {local})"                    # початок місцевої доби / тижня / місяця
            # коротші за добу кошики рахуються від місцевої півночі: доба ділиться на них націло
            n = (self._q(f"select datediff('{unit}', {start}, {start})", [lo, hi]).fetchone()[0] if unit else int(wh // step - wl // step)) + 1
            if n <= bins:
                break
        if n > self.TIME_BUCKETS_MAX:
            raise ValueError(f"період даних завеликий для шкали часу: {n} місяців (щонайбільше {self.TIME_BUCKETS_MAX}); "
                             "залиште на сцені набори з ближчими датами")
        # why: межі будуються в місцевому часі й лише тоді переводяться в UTC — доба переходу на літній час має 23 або 25 годин,
        # а коротші за добу кошики стають на місцеву північ, тож вікно «уся доба» лягає точно по межах кошиків
        every = f"interval 1 {unit}" if unit else f"interval {step} second"
        e = self._q(f"select distinct epoch(timezone('{tz}', x)) from generate_series({start} - {every}, {local} + {every}, {every}) g(x) "
                    "order by 1", [lo, hi]).fetchall()
        e = np.array([round(x) for x, in e], dtype=np.int64)
        # запас із країв зрізається: перша межа — остання не пізніша за перший рядок, остання — перша пізніша за останній рядок
        e = e[np.searchsorted(e, lo, side="right") - 1:np.searchsorted(e, hi, side="right") + 1]
        self.con.register("_tl", {"i": np.arange(len(e) - 1), "t0": e[:-1], "t1": e[1:]})

        def hist(name, where, zone):
            _, src, p = self._scope(name, where, None, None, zone)
            # asof: рядок іде до кошика з найпізнішим початком, що не пізніше за нього; рядок поза шкалою лишається без кошика
            r = self._q(f"select case when s < t1 then i end, count(*) from (select {sec[name]} as s {src}) asof left join _tl on s >= t0 "
                        "where s is not null group by 1", p).fetchall()
            out = np.zeros(len(e) - 1, np.int64)
            for i, k in r:
                if i is not None:
                    out[i] = k
            return out, sum(k for i, k in r if i is None)

        whole, series = {}, []
        for name, where, zone in filters:
            try:
                if name not in whole:
                    whole[name] = hist(name, None, None)
                count, outside = whole[name] if not where and zone is None else hist(name, where, zone)
            except ValueError as err:
                series.append({"error": str(err)})
                continue
            series.append({"count": count.tolist(), "covered": (whole[name][0] > 0).astype(int).tolist(), "outside": int(outside)})
        return {"step_s": step, "t": e[:-1].tolist(), "end": int(e[-1]), "series": series}

    @_locked
    def aggregate(self, name, by, measure=None, agg="count", where=None, time_from=None, time_to=None, zone=None, limit=50, tz="UTC",
                  extra=None, path=None) -> dict:
        """Кошики time:* рахуються в поясі tz (IANA, типово UTC); time:dow — день тижня ISO (1 = пн), time:hourofday — 0…23."""
        m, src, p = self._scope(name, where, time_from, time_to, zone, extra=extra, tz=tz)
        by = [by] if isinstance(by, str) else list(by or [])
        keys, time_keys, other_keys = [], [], []
        for i, b in enumerate(by):
            if str(b).startswith("time:"):
                u = b[5:]
                if u not in _UNITS:
                    raise ValueError(f"невідомий крок часу «{b}»; доступні: {', '.join('time:' + u for u in _UNITS)}")
                t = self._local(m, tz)
                expr = f"isodow({t})" if u == "dow" else f"hour({t})" if u == "hourofday" else f"date_trunc('{u}', {t})"
                keys.append(f"{expr} as _k{i}")
                time_keys.append(f"_k{i}")
            else:
                keys.append(f"{self._col(m, b)} as _k{i}")
                other_keys.append(f"_k{i}")
        value = self._value(m, agg, measure)
        order = ", ".join(time_keys + ["_v desc nulls last"] + other_keys)
        inner = f"select {', '.join(keys + [f'{value} as _v', 'count(*) as _n'])} {src} group by all"
        if path is not None:   # уся таблиця груп — у файл, у відповідь лише перші limit
            fmt = {".parquet": "parquet", ".csv": "csv"}.get(os.path.splitext(str(path))[1].lower())
            if not fmt:
                raise ValueError("файл має закінчуватися на .parquet або .csv")
            names = ", ".join(f'_k{i} as "{str(b).replace(chr(34), "")}"' for i, b in enumerate(by))
            self._q(f"copy (select {names}{', ' if by else ''}_v as value, _n as rows from ({inner}) order by {order}) "
                    f"to '{_sql_path(path)}' (format {fmt})", p)
        res = self._q(f"select *, count(*) over () as _g, sum(_n) over () as _t from ({inner}) "
                      f"order by {order} limit ?", p + [int(limit)]).fetchall()
        k = len(by) + 1
        return {"columns": by + ["value"], "rows": [[_js(v) for v in r[:k]] for r in res],
                "total_groups": res[0][-2] if res else 0, "truncated": bool(res) and res[0][-2] > len(res),
                "count": int(res[0][-1]) if res else 0}

    @_locked
    def points(self, name, where=None, time_from=None, time_to=None, zone=None, limit=5000, columns=None, tz=None) -> dict:
        """Не більше limit рядків з координатами (понад limit — кожен k-й). "t" — час рядків у цілих секундах епохи UTC
        (None — порожній), якщо набір має часовий стовпець; інакше "t" — None."""
        m, src, p = self._scope(name, where, time_from, time_to, zone, geo=True, tz=tz)
        cols = list(dict.fromkeys(columns or []))
        ts = f"cast(floor(epoch(cast({self._time(m)} as timestamp))) as bigint)" if m["time"] else "null"
        sel = ", ".join(["_lon", "_lat", ts] + [self._col(m, c) for c in cols])
        n = self._q(f"select count(*) {src}", p).fetchone()[0]
        k = max(1, math.ceil(n / max(1, int(limit))))
        # every k-th row by _rid: the same filter always gives the same sample
        res = self._q(f"select * exclude (_rid, _i) from (select {sel}, _rid, row_number() over (order by _rid) as _i {src}) "
                      f"where (_i - 1) % ? = 0 order by _rid", p + [k]).fetchall()
        return {"n_total": n, "lon": np.array([r[0] for r in res], dtype=float), "lat": np.array([r[1] for r in res], dtype=float),
                "t": [r[2] for r in res] if m["time"] else None, "rows": [dict(zip(cols, map(_js, r[3:]))) for r in res]}

    @_locked
    def grid(self, name, cell_m=None, measure=None, agg="count", where=None, time_from=None, time_to=None, zone=None, max_cells=4000,
             tz=None, lat0=None) -> dict:
        """lat0 — широта, за якою метри клітинки стають градусами довготи (типово середня широта вибірки; іде у відповідь):
        з тими самими cell_m і lat0 інша вибірка лягає на ті самі клітинки."""
        m, src, p = self._scope(name, where, time_from, time_to, zone, geo=True, tz=tz)
        value = self._value(m, agg, measure)
        if cell_m is not None and not cell_m > 0:
            raise ValueError("cell_m має бути додатним числом метрів")
        n, mid = self._q(f"select count(*), avg(_lat) {src}", p).fetchone()
        lat0 = mid if lat0 is None else float(lat0)
        if not n:
            return {"cell_m": float(cell_m or _NICE[0]), "cells": [], "n": 0, "max": 0.0, "lat0": lat0}
        ij = "cast(floor(_lon / ?) as bigint) as _i, cast(floor(_lat / ?) as bigint) as _j"
        # an explicit cell_m that would exceed max_cells is bumped to the next nice size instead of flooding the map
        for size in ([float(cell_m)] + [s for s in _NICE if s > cell_m] if cell_m else _NICE):
            dy = size / _M_PER_DEG
            dx = dy / max(math.cos(math.radians(lat0)), 0.01)
            if self._q(f"select count(*) from (select distinct {ij} {src})", [dx, dy] + p).fetchone()[0] <= max_cells:
                break
        res = self._q(f"select {ij}, cast({value} as double), count(*) {src} group by 1, 2", [dx, dy] + p).fetchall()
        cells = [{"bounds": [i * dx, j * dy, (i + 1) * dx, (j + 1) * dy], "value": v, "count": c} for i, j, v, c in res]
        return {"cell_m": float(size), "cells": cells, "n": n, "lat0": lat0,
                "max": max((c["value"] for c in cells if c["value"] is not None), default=0.0)}

    @_locked
    def frame(self, name, where=None, zone=None):
        """Рамка density_png [w, s, e, n] для всіх рядків фільтра, без вікна часу (None — рядків із координатами немає):
        растр будь-якого вікна часу вміщається в неї цілком."""
        _, src, p = self._scope(name, where, None, None, zone, geo=True)
        b = self._q(f"select min(_lon), min(_lat), max(_lon), max(_lat) {src}", p).fetchone()
        return None if b[0] is None else _pad(*map(float, b))

    @_locked
    def density_png(self, name, where=None, time_from=None, time_to=None, zone=None, width=1024, tz=None, bounds=None, vmax=None) -> dict:
        """bounds — готова рамка [w, s, e, n] замість рамки вибірки: растр іншої вибірки має той самий розмір і місце
        (порожня вибірка — повністю прозорий). vmax — рядків у пікселі на верху шкали замість максимуму цього растра:
        растри з однаковим vmax можна порівнювати; "max" у відповіді — завжди власний максимум растра."""
        if vmax is not None and not 0 < vmax < math.inf:
            raise ValueError("vmax має бути додатним числом")
        _, src, p = self._scope(name, where, time_from, time_to, zone, geo=True, tz=tz)
        r = self._q(f"select _lon, _lat {src}", p).fetchnumpy()
        lon, lat = np.asarray(r["_lon"], float), np.asarray(r["_lat"], float)
        if bounds is not None:
            w, s, e, n = map(float, bounds)
            if not (w < e and s < n):
                raise ValueError("bounds — [захід, південь, схід, північ]: захід < схід, південь < північ")
        elif not len(lon):
            return {"png": _png(np.zeros((1, 1, 4), np.uint8)), "bounds": None, "n": 0, "max": 0}
        else:
            w, s, e, n = _pad(float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max()))
        width = max(16, min(int(width), 4096))
        aspect = (n - s) / ((e - w) * max(math.cos(math.radians((s + n) / 2)), 0.01))
        height = max(1, min(round(width * aspect), 4 * width))
        h = np.histogram2d(lat, lon, bins=[height, width], range=[[s, n], [w, e]])[0][::-1]  # north-up
        t = np.minimum(np.log1p(h) / np.log1p(max(vmax or h.max(), 1.0)), 1.0)   # max(…, 1): порожній растр не ділить на нуль
        rgba = np.zeros((height, width, 4), np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = np.round(235 * (1 - t))  # yellow -> red
        rgba[..., 3] = np.where(h > 0, 110 + 145 * t, 0)
        return {"png": _png(rgba), "bounds": [w, s, e, n], "n": int(len(lon)), "max": int(h.max())}
