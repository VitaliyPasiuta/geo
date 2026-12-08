"""Геоядро для LLM-агента: інструменти над Store (об'єкти, шари), Tables (набори даних), Gazetteer і шарами місцевості району.
Модель передає назви, id і параметри; назад ідуть числа, короткий текст та id — без координатних масивів і рядків даних."""
from __future__ import annotations
import copy
import datetime as dt
import decimal
import inspect
import json
import math
import os
import re
import threading
import time
from collections import deque
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, mapping, shape as to_shape
from shapely.ops import unary_union
from . import crs as CRS, ops
from .layers import region as R, vector
from .describe import describe_geom
from .gazetteer import Gazetteer
from .store import Store
from .tables import Tables

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = ("locate", "shape", "derive", "combine", "relate", "find", "aggregate", "describe", "show", "load",
         "info", "terrain", "select", "features", "visibility", "sightline", "profile", "route", "collect", "pick", "remove",
         "add", "export")
LAYERS = ("roads", "water", "places")
VECTOR_LAYERS = ("roads", "rail", "power", "water", "landuse", "places", "buildings")
ASPECTS = {"cover": ("cover",), "relief": ("dem",), "water": ("water", "water_seasonality"), "soil": ("soil_clay",), "roads": ("roads",)}
ROADS_STRIP_M = 100        # для лінії чи точки дороги рахуються в цій смузі
MAX_VIEWS = 20
AUTO_POINTS_MAX = 5000
MAX_SAMPLE = 100
MAX_REFS = 5000
MAX_ADD = 500                # об'єктів за один add
MAX_ADD_BYTES = 50_000_000  # файл для add
ANYWHERE_MAX = 500           # пошук за назвою без зони: стільки об'єктів шару щонайбільше
MAX_EXPORT_VERTICES = 5000   # вершин у відповіді export; більше — simplify_m або path
CLASS_KEYS = ("class", "highway", "waterway", "natural", "place", "man_made")
RELATION_UK = {"disjoint": "не перетинається з", "touches": "торкається", "crosses": "перетинає", "overlaps": "частково перекривається з",
               "within": "лежить усередині", "contains": "містить", "equals": "збігається з"}
_COORD_KEYS = {"lon", "lat", "bbox", "bounds", "centroid", "coordinates"}


def parts(geom) -> list:
    """Частини геометрії в порядку посилань «id/k»: полігони — за площею, лінії — за довжиною (найбільші першими);
    точки — у порядку збереження (інструменти зберігають їх уже відсортованими за важливістю)."""
    ps = list(getattr(geom, "geoms", [geom]))
    if ps and ps[0].geom_type.endswith("Polygon"):
        return sorted(ps, key=lambda g: -ops.measure(g)["area_m2"])
    if ps and "Line" in ps[0].geom_type:
        return sorted(ps, key=lambda g: -ops.length_m(g))
    return ps


class Ambiguous(ValueError):
    """Місце не визначилось однозначно: payload іде клієнту як є (error + candidates)."""
    def __init__(self, payload: dict):
        super().__init__(payload["error"])
        self.payload = payload


class NotFound(ValueError):
    """Місце, джерело, ціль чи файл не знайдено (код помилки not_found)."""


# Машинний код помилки поруч із текстом: клієнт розрізняє випадки без розбору тексту. Порядок важливий: підкласи першими.
ERROR_CODES = ((Ambiguous, "ambiguous"), (R.NoRegion, "no_region"), (R.LayerMissing, "layer_missing"),
               (R.OutsideRegion, "outside_region"), (NotFound, "not_found"), (KeyError, "not_found"), (ValueError, "bad_params"))
SESSION_RE = re.compile(r"[A-Za-z0-9._:@-]{1,128}")
MAX_SESSIONS = 64


def _digits(key: str):
    if key in _COORD_KEYS:
        return 6
    if key.endswith(("_m", "_m2", "_deg")):
        return 1
    if key.endswith(("_km", "_km2")):
        return 3
    if key.startswith("share") or key in ("score", "confidence"):
        return 3
    return None


def clean(v, key: str = ""):
    """JSON-безпечний вигляд: numpy → python, NaN/inf → None, округлення за назвою ключа (списки успадковують ключ)."""
    if isinstance(v, dict):
        return {str(k): clean(x, str(k)) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [clean(x, key) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist(), key)
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, decimal.Decimal):
        v = float(v)
    if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
        return v
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        d = _digits(key)
        return v if d is None else round(v, d)
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return v.isoformat()
    return str(v)


def _feature_class(props: dict):
    return next((props[k] for k in CLASS_KEYS if props.get(k)), None)


# Один словник назв: українське слово у where по class → [(атрибут OSM, значення)]. Дані, а не гілки коду.
_BRIDGE = ("yes", "viaduct", "aqueduct", "boardwalk", "covered", "movable", "cantilever", "trestle")
CLASS_WORDS = {
    "забудова": [("class", ("residential", "industrial", "commercial", "retail", "construction", "garages"))],
    "житлова": [("class", ("residential",))], "промислова": [("class", ("industrial",))],
    "ліс": [("class", ("forest", "wood"))], "ліси": [("class", ("forest", "wood"))],
    "поле": [("class", ("farmland",))], "поля": [("class", ("farmland",))], "рілля": [("class", ("farmland",))],
    "луг": [("class", ("meadow", "grassland", "grass"))], "сад": [("class", ("orchard",))], "виноградник": [("class", ("vineyard",))],
    "болото": [("class", ("wetland",))], "водойма": [("class", ("water", "reservoir", "basin", "pond"))],
    "річка": [("class", ("river",))], "струмок": [("class", ("stream", "ditch", "drain"))], "канал": [("class", ("canal",))],
    "міст": [("bridge", _BRIDGE)], "мости": [("bridge", _BRIDGE)], "брід": [("ford", ("yes", "stepping_stones"))],
    "броди": [("ford", ("yes", "stepping_stones"))], "тунель": [("tunnel", ("yes", "culvert", "building_passage"))],
    "леп": [("class", ("line", "minor_line"))], "підстанція": [("class", ("substation",))],
    "ґрунтовка": [("class", ("track",))], "залізниця": [("class", ("rail",))],
    "село": [("class", ("village", "hamlet"))], "місто": [("class", ("city", "town"))],
}


def _alias(col, op, val):
    """where по class українськими словами → [(атрибут, значення)] зі CLASS_WORDS; None — жодне слово не зі словника."""
    words = val if isinstance(val, list) else [val]
    if col != "class" or op not in ("eq", "ne", "in", "contains") or not all(isinstance(v, str) for v in words):
        return None
    pairs, hit = [], False
    for v in (v.strip().casefold() for v in words):
        keys = [k for k in CLASS_WORDS if (len(v) >= 3 and v in k if op == "contains" else v == k)]
        hit |= bool(keys)
        pairs += [p for k in keys for p in CLASS_WORDS[k]] or [("class", (v,))]
    return pairs if hit else None


def _check_where(where) -> None:
    """Українське слово в where по class, якого немає в CLASS_WORDS, дало б мовчки 0 збігів (значення OSM — латиницею)."""
    for w in where or []:
        if not isinstance(w, dict):
            raise ValueError(f"where — список умов {{column, op, value}}; отримано {w!r}")
        vals = w.get("value") if isinstance(w.get("value"), list) else [w.get("value")]
        if w.get("column") != "class":
            continue
        bad = [v for v in vals if isinstance(v, str) and re.search(r"[а-яіїєґ]", v.casefold())
               and _alias("class", w.get("op", "eq"), v) is None]
        if bad:
            raise ValueError(f"слів {bad} немає в словнику класів; українською: {', '.join(CLASS_WORDS)}; "
                             "або значення OSM латиницею (часті — у geo_info, attributes шару)")


def _props_match(props: dict, where) -> bool:
    """Той самий формат where, що й у Tables, але для властивостей об'єктів шару: будь-який атрибут (bridge, surface...),
    псевдоколонка class = тип об'єкта, українські слова для class — зі словника CLASS_WORDS."""
    for w in where or []:
        col, op, val = w.get("column"), w.get("op", "eq"), w.get("value")
        x = _feature_class(props) if col == "class" else props.get(col)
        if (pairs := _alias(col, op, val)) is not None:
            ok = any((_feature_class(props) if c == "class" else props.get(c)) in vs for c, vs in pairs) != (op == "ne")
        elif op in ("eq", "ne"):
            ok = (x == val) == (op == "eq")
        elif op == "in":
            ok = x in (val or [])
        elif op == "contains":
            ok = x is not None and str(val).casefold() in str(x).casefold()
        else:
            raise ValueError(f"для шарів where підтримує eq, ne, in, contains; отримано {op}")
        if not ok:
            return False
    return True


class GeoService:
    def __init__(self, osm_dir: str | None = None, gaz_dir: str | None = None):
        osm_dir = osm_dir or os.environ.get("OSM_DIR", "data/osm")
        gaz_dir = gaz_dir or os.environ.get("GAZ_DIR", "data/gazetteer")
        self.store = Store()
        self.tables = Tables()
        self.gaz = Gazetteer(osm_dir, gaz_dir)
        for name in LAYERS:   # відносні шляхи — від кореня репозиторію, як у Gazetteer (MCP і тести мають різний cwd)
            self.store.load_geojson_layer(name, os.path.join(ROOT, osm_dir, f"{name}.geojson"))
        self.views: dict[str, dict] = {}      # id -> {"meta": view dict, "body": bytes, "media": str}
        self._view_n = 0
        self._coord_n = 0
        self._bump = 0                        # зміни, яких Store не бачить (views, shown, datasets)
        self._refs: dict[str, object] = {}    # refs із відповідей locate/find -> геометрія, щоб модель передавала їх далі
        self._lock = threading.RLock()        # duckdb-з'єднання і Store не потокобезпечні, а FastAPI кличе з пулу потоків
        self.steps: deque = deque(maxlen=200)  # журнал викликів інструментів: UI показує, як агент дійшов до відповіді
        self._step_n = 0
        self._src = "mcp"                     # хто викликає зараз (call): об'єкти користувача (ui) асистент не видаляє без прохання
        self._root = self                     # сервіс із довідником і наборами даних; сеанси — його копії (session)
        self._sessions: dict[str, GeoService] = {}

    # ---------------- сеанси ----------------

    def session(self, sid: str = "") -> GeoService:
        """Сервіс сеансу sid: своя сцена (об'єкти, відображення, посилання, журнал кроків); довідник, шари району, шари карти
        й набори даних — спільні. Порожній sid — спільна сцена. Не більше MAX_SESSIONS сеансів, найдавніший витісняється.
        Сеанс лише розділяє сцени, а не захищає їх: хто знає чужий sid, бачить його сцену (захист — токен, див. geo.access)."""
        root = self._root
        if not sid:
            return root
        if not isinstance(sid, str) or not SESSION_RE.fullmatch(sid):
            raise ValueError("сеанс — до 128 знаків: латинські літери, цифри, . _ : @ -")
        with root._lock:
            s = root._sessions.pop(sid, None)
            if s is None:
                s = copy.copy(root)
                s.store = root.store.fork()
                s.views, s._refs, s.steps = {}, {}, deque(maxlen=200)
                s._view_n = s._coord_n = s._bump = s._step_n = 0
            root._sessions[sid] = s
            while len(root._sessions) > MAX_SESSIONS:
                root._sessions.pop(next(iter(root._sessions)))
            return s

    # ---------------- диспетчер ----------------

    def call(self, tool: str, params: dict | None = None, src: str = "mcp", session: str = "") -> dict:
        if session:
            try:
                svc = self.session(session)
            except ValueError as e:
                return {"error": str(e), "code": "bad_params"}
            return svc.call(tool, params, src)
        t = time.perf_counter()
        with self._lock:
            self._src = src
            out = self._call(tool, params)
        self.log("geo_" + tool, params, out, (time.perf_counter() - t) * 1000, src)
        return out

    def log(self, tool: str, params, result, ms: float, src: str = "mcp") -> None:
        """src: mcp — зовнішній агент, agent — агент сервера, ui — дія користувача на карті."""
        with self._lock:
            self._step_n += 1
            self.steps.append({"n": self._step_n, "tool": tool, "params": params or {}, "result": result, "ms": round(ms, 1), "src": src})

    def steps_after(self, n: int = 0) -> list:
        with self._lock:
            return [s for s in self.steps if s["n"] > n]

    def _call(self, tool: str, params: dict | None = None) -> dict:
        if tool not in TOOLS:
            return {"error": f"невідомий інструмент {tool}", "code": "unknown_tool", "hint": "доступні: " + ", ".join(TOOLS)}
        fn = getattr(self, tool)
        try:
            inspect.signature(fn).bind(**(params or {}))
        except TypeError as e:
            return {"error": f"невірні параметри {tool}: {e}", "code": "bad_params", "hint": f"{tool}{inspect.signature(fn)}"}
        try:
            with self._lock:
                return clean(fn(**(params or {})))
        except (KeyError, ValueError) as e:
            code = next(c for cls, c in ERROR_CODES if isinstance(e, cls))
            if isinstance(e, Ambiguous):
                return clean({**e.payload, "code": code})
            return {"error": str(e.args[0]) if e.args else str(e), "code": code}
        except Exception as e:  # noqa: BLE001
            return {"error": f"внутрішня помилка {tool}: {type(e).__name__}: {e}", "code": "internal",
                    "hint": "перевірте параметри або спростіть запит"}

    @property
    def version(self) -> int:
        return self.store.version + self._bump

    # ---------------- посилання на місця та геометрії ----------------

    def _remember(self, ref: str, geom) -> None:
        self._refs.pop(ref, None)
        self._refs[ref] = geom
        while len(self._refs) > MAX_REFS:
            self._refs.pop(next(iter(self._refs)))

    def _loc(self, ref) -> tuple[float, float]:
        if isinstance(ref, dict) and "lon" in ref and "lat" in ref:
            ref = [ref["lon"], ref["lat"]]
        if isinstance(ref, (list, tuple)):
            if len(ref) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in ref):
                raise ValueError(f"координати мають бути [lon, lat], отримано {ref!r}")
            lon, lat = float(ref[0]), float(ref[1])
            if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                raise ValueError(f"координати поза діапазоном: {ref!r} (порядок [lon, lat])")
            return lon, lat
        if isinstance(ref, str) and ref.strip():
            g = self._resolve(ref)
            if g is not None:
                c = g if g.geom_type == "Point" else g.centroid
                return c.x, c.y
            r = self.locate(query=ref)
            cands = r["candidates"]
            if r["resolved"] and (cands[0].get("score") or 0) >= 0.9:
                return cands[0]["lon"], cands[0]["lat"]
            if not cands:
                raise NotFound(f"місце «{ref}» не знайдено: це не id об'єкта ({', '.join(self.store.ids()) or 'об’єктів немає'}), "
                                 "не координати і не назва з довідника")
            raise Ambiguous({"error": f"місце «{ref}» визначено неоднозначно — уточніть у користувача і передайте ref обраного кандидата",
                             "candidates": [{k: c.get(k) for k in ("ref", "name", "kind", "admin", "lon", "lat", "score", "note")} for c in cands]})
        raise ValueError(f"посилання на місце має бути [lon, lat], id об'єкта або назвою; отримано {ref!r}")

    # Граматика посилань: id об'єкта сцени «pg3»; частина мультиоб'єкта «pg3/2» (1 — найбільша, див. parts());
    # точка на лінії «ln3@1250» (метри від початку; також «ln3@1.25km»); відрізок лінії «ln3@1250-3400»; об'єкт шару OSM «roads:1234» (vector.feature_ref);
    # ref кандидата locate «place:137» / «coord:4»; координати [lon, lat]; назва з довідника.
    def _resolve(self, ref):
        """Геометрія за рядковим посиланням або None (тоді _loc пробує координати й назви)."""
        if not isinstance(ref, str) or not ref.strip():
            return None
        ref = ref.strip()
        if self.store.has(ref):
            return self.store.get(ref).geom
        if ref in self._refs:
            return self._refs[ref]
        m = re.fullmatch(r"([a-z]+\d+)/(\d+)", ref)
        if m and self.store.has(m[1]):
            ps = parts(self.store.get(m[1]).geom)
            k = int(m[2])
            if not 1 <= k <= len(ps):
                raise ValueError(f"у {m[1]} лише {len(ps)} частин (1 — найбільша); отримано {ref}")
            return ps[k - 1]
        m = re.fullmatch(r"([a-z]+\d+)@(\d+(?:\.\d+)?)(km|m)?-(\d+(?:\.\d+)?)(km|m)?", ref)
        if m and self.store.has(m[1]):
            g = self.store.get(m[1]).geom
            if "Line" not in g.geom_type:
                raise ValueError(f"{m[1]} — не лінія; «@від-до» працює лише для ліній")
            a, b = (float(m[i]) * (1000 if m[i + 1] == "km" else 1) for i in (2, 4))
            if not a < b:
                raise ValueError(f"відрізок {ref}: початок має бути меншим за кінець (метри від початку лінії)")
            return ops.segment_m(g, a, b)
        m = re.fullmatch(r"([a-z]+\d+)@(\d+(?:\.\d+)?)(km|m)?", ref)
        if m and self.store.has(m[1]):
            g = self.store.get(m[1]).geom
            if "Line" not in g.geom_type:
                raise ValueError(f"{m[1]} — не лінія; «@відстань» працює лише для ліній")
            return ops.point_along_m(g, float(m[2]) * (1000 if m[3] == "km" else 1))
        m = re.fullmatch(r"([a-z_]+):(\d+(?:\.\d+)?)", ref)
        if m and m[1] in VECTOR_LAYERS and R.current() is not None:
            g, _ = vector.get(R.current(), ref)
            self._remember(ref, g)
            return g
        return None

    def _geom(self, ref):
        g = self._resolve(ref)
        return g if g is not None else Point(*self._loc(ref))

    def _zone(self, within, near, radius_m):
        """Полігон-фільтр для наборів даних: within (площинний об'єкт) або коло radius_m навколо near."""
        if within is not None:
            g = self._geom(within)
            if g.geom_type not in ("Polygon", "MultiPolygon"):
                raise ValueError(f"within={within!r} — не полігон; зробіть derive(op='buffer', of=..., distance_m=...) і передайте його id")
            return g
        if near is not None:
            if not radius_m or radius_m <= 0:
                raise ValueError("для near у наборі даних потрібен radius_m > 0")
            return ops.buffer_m(self._geom(near), float(radius_m))
        return None

    def _put(self, geom, *, name, kind, origin) -> dict:
        geom, warnings = ops.validate(geom)
        if geom.is_empty:
            raise ValueError("результат — порожня геометрія")
        obj = self.store.put(geom, name=name, kind=kind, origin=origin, props={"by": self._src})
        out = {**self.store.summary(obj.id), "warnings": warnings}
        if geom.geom_type.startswith("Multi") or geom.geom_type == "GeometryCollection":
            out["parts"] = len(parts(geom))   # кожна частина — «<id>/k», 1 — найбільша
        return out

    # ---------------- інструменти ----------------

    def locate(self, query, near=None, limit=5, crs=None) -> dict:
        query = str(query).strip()
        if not query:
            raise ValueError("порожній запит")
        near_pt = Point(*self._loc(near)) if near is not None else None
        cands = []
        for c in CRS.parse_coords(query, crs):
            p = Point(c["lon"], c["lat"])
            self._coord_n += 1
            cands.append({"ref": f"coord:{self._coord_n}", "name": CRS.format_coords(c["lon"], c["lat"])["dd"], "kind": "coordinates",
                          "admin": self.gaz.admin_of(c["lon"], c["lat"]), "lon": c["lon"], "lat": c["lat"],
                          "format": c.get("format"), "source_crs": c.get("source_crs"), "note": c.get("note"), "score": c.get("confidence"),
                          "distance_m": ops.distance_m(near_pt, p) if near_pt is not None else None,
                          "direction": ops.heading_name(ops.bearing_deg(near_pt, p)) if near_pt is not None and not near_pt.equals(p) else None})
        if not cands:
            for c in self.gaz.search(query, near=(near_pt.x, near_pt.y) if near_pt is not None else None, limit=limit):
                cands.append({**c, "format": None, "source_crs": None, "note": None})
        cands.sort(key=lambda c: -(c.get("score") or 0))     # стабільне: порядок довідника (відстань) зберігається
        cands = cands[:max(1, int(limit))]
        for c in cands:
            self._remember(c["ref"], Point(c["lon"], c["lat"]))
        top = [c.get("score") or 0 for c in cands[:2]]
        # «явно найкращий»: впевнений збіг із відривом від другого (GK без підказки дає 0.6/0.4 — це не впевнено)
        resolved = len(cands) == 1 or (len(cands) > 1 and top[0] >= 0.9 and top[0] - top[1] >= 0.05)
        out = {"candidates": cands, "resolved": resolved}
        if not cands:
            out["note"] = "нічого не знайдено: ні координат, ні назви в довіднику"
        elif not resolved:
            out["note"] = "кілька рівноцінних кандидатів — уточніть у користувача і передайте далі ref обраного"
        return out

    @staticmethod
    def _azimuth(value, kind, unit, declination_deg, lon, lat) -> float:
        """Азимут будь-якого типу (true / grid — дирекційний / magnetic) в одиницях deg чи mil6000 → істинний, градуси."""
        return CRS.to_true_azimuth(float(value), kind or "true", unit or "deg", lon, lat, declination_deg)

    def shape(self, kind, points=None, center=None, radius_m=None, azimuth_from=None, azimuth_to=None, name=None,
              azimuth_kind="true", azimuth_unit="deg", declination_deg=None) -> dict:
        if kind in ("circle", "sector"):
            if center is None or not radius_m or radius_m <= 0:
                raise ValueError(f"{kind}: потрібні center і radius_m > 0 (метри)")
            lon, lat = self._loc(center)
            if kind == "circle":
                geom, origin = ops.circle(lon, lat, float(radius_m)), f"shape(circle r={radius_m:g} m)"
            else:
                if azimuth_from is None or azimuth_to is None:
                    raise ValueError("sector: потрібні azimuth_from і azimuth_to (за годинниковою стрілкою; тип — azimuth_kind)")
                azimuth_from, azimuth_to = (self._azimuth(v, azimuth_kind, azimuth_unit, declination_deg, lon, lat)
                                            for v in (azimuth_from, azimuth_to))
                geom = ops.sector(lon, lat, float(radius_m), azimuth_from, azimuth_to)
                origin = f"shape(sector r={radius_m:g} m, {azimuth_from:g}°→{azimuth_to:g}°)"
        elif kind in ("point", "line", "polygon"):
            pts = [self._loc(p) for p in (points or ([center] if center is not None else []))]
            need = {"point": 1, "line": 2, "polygon": 3}[kind]
            if len(pts) < need or (kind == "point" and len(pts) != 1):
                raise ValueError(f"{kind}: потрібно {'рівно 1 точку' if kind == 'point' else f'щонайменше {need} точки'} у points, отримано {len(pts)}")
            geom = Point(pts[0]) if kind == "point" else ops.densify(LineString(pts) if kind == "line" else Polygon(pts))
            origin = f"shape({kind}, точок: {len(pts)})" if kind != "point" else "shape(point)"
        else:
            raise ValueError(f"невідомий kind={kind!r}; доступні: point, line, polygon, circle, sector")
        return self._put(geom, name=name, kind=kind, origin=origin)

    def derive(self, op, of, distance_m=None, bearing_deg=None, name=None, azimuth_kind="true", azimuth_unit="deg",
               declination_deg=None) -> dict:
        g = self._geom(of)
        if op == "buffer":
            if not distance_m:
                raise ValueError("buffer: потрібен distance_m (метри, ненульовий)")
            out, origin = ops.buffer_m(g, float(distance_m)), f"derive(buffer {of} {distance_m:g} m)"
        elif op == "offset":
            if distance_m is None or bearing_deg is None:
                raise ValueError("offset: потрібні bearing_deg (істинний азимут) і distance_m (метри)")
            c = g if g.geom_type == "Point" else g.centroid
            bearing_deg = self._azimuth(bearing_deg, azimuth_kind, azimuth_unit, declination_deg, c.x, c.y)
            out = Point(ops.offset(c.x, c.y, bearing_deg, float(distance_m)))
            origin = f"derive(offset {of} {distance_m:g} m, азимут {bearing_deg:g}°)"
        elif op == "centroid":
            out, origin = g.centroid, f"derive(centroid {of})"
        elif op == "hull":
            out, origin = g.convex_hull, f"derive(hull {of})"
        elif op == "envelope":
            out, origin = g.envelope, f"derive(envelope {of})"
        else:
            raise ValueError(f"невідомий op={op!r}; доступні: buffer, offset, centroid, hull, envelope")
        return self._put(out, name=name, kind=op, origin=origin)

    def combine(self, op, a, b, name=None) -> dict:
        if op not in ("intersection", "union", "difference"):
            raise ValueError(f"невідомий op={op!r}; доступні: intersection, union, difference")
        g = ops.combine(op, self._geom(a), self._geom(b))
        if g is None or g.is_empty:
            return {"empty": True}
        return self._put(g, name=name, kind=op, origin=f"combine({op} {a}, {b})")

    def relate(self, a, b, tolerance_m=1.0) -> dict:
        r = dict(ops.relate(self._geom(a), self._geom(b), float(tolerance_m)))
        text = f"{a} {RELATION_UK.get(r.get('relation'), r.get('relation'))} {b}"
        ov = r.get("overlap") or {}
        if ov.get("area_m2"):
            text += f", спільна площа {ov['area_m2'] / 1e6:.3f} км² ({ov.get('share_of_a', 0) * 100:.0f}% від {a})"
        elif ov.get("length_m"):
            line_id, share = (a, ov["share_of_a"]) if "share_of_a" in ov else (b, ov.get("share_of_b", 0))
            text += f", спільна довжина {ov['length_m']:.0f} м ({share * 100:.0f}% від {line_id})"
        if not r.get("intersects") and r.get("distance_m"):
            text += f"; відстань {r['distance_m']:.0f} м, {b} на {r.get('direction')} від {a}"
        return {**r, "a": a, "b": b, "text": text + "."}

    def find(self, source, within=None, near=None, radius_m=None, nearest=None, where=None, time_from=None, time_to=None,
             limit=20, sample=0, columns=None) -> dict:
        limit = max(1, int(limit))
        r = R.current()
        if r is not None and source in VECTOR_LAYERS and r.has(source):
            return self._find_layer(source, within, near, radius_m, nearest, where, limit, region=r)
        if source in {l["name"] for l in self.store.layers()}:
            return self._find_layer(source, within, near, radius_m, nearest, where, limit)
        if self.tables.has(source):
            f = dict(where=where, time_from=time_from, time_to=time_to, zone=self._zone(within, near, radius_m))
            n = self.tables.count(source, **f)
            out = {"source": source, "kind": "dataset", "count": n, "within": within,
                   "filters": {"where": where, "time_from": time_from, "time_to": time_to, "near": near, "radius_m": radius_m}}
            if sample and sample > 0:
                out["sample"] = self.tables.points(source, limit=min(int(sample), MAX_SAMPLE), columns=columns, **f)["rows"]
            return out
        raise NotFound(self._unknown_source(source))

    def _unknown_source(self, source) -> str:
        r = R.current()
        names = {l["name"] for l in self.store.layers()} | ({n for n in VECTOR_LAYERS if r.has(n)} if r else set())
        return (f"джерело {source!r} не знайдено; шари: {', '.join(sorted(names)) or '—'}; "
                f"набори даних: {', '.join(self.tables.names()) or '— (завантажте через load)'}")

    def _vector_hits(self, region, source, zone, ref, radius_m, k) -> list[dict]:
        from .layers import vector
        if zone is not None:
            rows = vector.query(region, source, geom=zone)
        elif radius_m:
            rows = vector.query(region, source, geom=ops.buffer_m(ref, float(radius_m)))
        else:   # k найближчих: розширюємо коло, доки не набереться k (як Store.query_layer)
            r = 2000.0
            while len(rows := vector.query(region, source, geom=ops.buffer_m(ref, r))) < k and r < 2e5:
                r *= 4
        return [{"ref": p.pop("_ref"), "geom": g, "props": p, "distance_m": ops.distance_m(ref, g)} for g, p in rows]

    def _find_layer(self, source, within, near, radius_m, nearest, where, limit, region=None) -> dict:
        _check_where(where)
        zone = self._geom(within) if within is not None else None
        ref = self._geom(near) if near is not None else zone
        capped = False
        if ref is None:
            hits, capped = self._anywhere(source, where, region)
        elif region is not None:
            hits = self._vector_hits(region, source, zone, ref, radius_m, int(nearest or limit))
        elif zone is not None:
            hits = self.store.query_layer(source, geom=zone)
        elif radius_m:
            hits = self.store.query_layer(source, geom=ref, radius_m=float(radius_m))
        else:
            hits = self.store.query_layer(source, geom=ref, k=int(nearest or limit))
        hits = [h for h in hits if _props_match(h["props"], where)]
        areal = zone is not None and zone.geom_type in ("Polygon", "MultiPolygon")
        items, inside_total = [], 0.0
        for h in hits:
            g, props = h["geom"], h["props"]
            inside = ops.length_m(g.intersection(zone)) if areal and "Line" in g.geom_type else None
            inside_total += inside or 0.0
            cls = _feature_class(props)
            dist = h["distance_m"] if near is None else ops.distance_m(ref, g)
            # ref шару району — рядок файлу («roads:308272», стабільний); демо-шару в пам'яті — індекс у шарі
            items.append({"ref": h.get("ref") or f"{source}#{h['index']}", "name": props.get("name") or cls or source, "class": cls,
                          "attrs": {k: v for k, v in props.items() if v not in (None, "") and k != "name" and k not in CLASS_KEYS
                                    and not k.startswith("_")},
                          "distance_m": dist, "direction": ops.heading_name(ops.bearing_deg(ref, g)) if ref is not None else None,
                          "inside_m": inside, "_geom": g})
        if near is not None:
            items.sort(key=lambda it: it["distance_m"])
        if nearest:
            items = items[:int(nearest)]
        count = len(items)
        for it in items[:limit]:
            self._remember(it["ref"], it.pop("_geom"))
        out = {"source": source, "kind": "layer", "count": count, "items": [{k: v for k, v in it.items() if k != "_geom"} for it in items[:limit]],
               "truncated": count > limit, "inside_km": inside_total / 1000.0}
        if capped:
            out["note"] = f"пошук по всьому району зупинився на {ANYWHERE_MAX} об'єктах — уточніть назву або задайте зону"
        return out

    def _anywhere(self, source, where, region) -> tuple[list[dict], bool]:
        """Об'єкти шару без зони — лише за умовою на name (інакше це вивантаження всього шару). → (hits, обрізано)."""
        by_name = [w for w in where or [] if w.get("column") == "name" and w.get("op", "eq") in ("eq", "contains")
                   and isinstance(w.get("value"), str) and w["value"].strip()]
        if not by_name:
            raise ValueError("без within чи near шар шукаю лише за назвою: where=[{\"column\": \"name\", \"op\": \"eq\" або "
                             "\"contains\", \"value\": ...}]; для іншого задайте зону (within) або місце (near)")
        if region is None:
            return [{**h, "distance_m": None} for h in self.store.query_layer(source)], False
        w = by_name[0]
        sql, val = ("name = ?", w["value"]) if w.get("op", "eq") == "eq" else ("lower(name) like ?", f"%{w['value'].strip().lower()}%")
        rows = vector.query(region, source, where_sql=sql, params=[val], limit=ANYWHERE_MAX + 1)
        return [{"ref": p.pop("_ref"), "geom": g, "props": p, "distance_m": None} for g, p in rows[:ANYWHERE_MAX]], len(rows) > ANYWHERE_MAX

    def aggregate(self, source, by, measure=None, agg="count", within=None, where=None, time_from=None, time_to=None, limit=50) -> dict:
        if not self.tables.has(source):
            raise NotFound(self._unknown_source(source))
        res = self.tables.aggregate(source, [by] if isinstance(by, str) else list(by), measure=measure, agg=agg, where=where,
                                    time_from=time_from, time_to=time_to, zone=self._zone(within, None, None), limit=int(limit))
        return {**res, "source": source, "within": within}

    def _card(self, name) -> dict:
        card = dict(self.tables.card(name))
        # значення текстових колонок — це вже дані рядків, моделі вони не потрібні
        card["columns"] = [{k: v for k, v in c.items() if not (k == "top_values" and c.get("role") == "text")} for c in card.get("columns", [])]
        return card

    def describe(self, target) -> dict:
        if target == "scene":
            objs = [self.store.summary(i) for i in self.store.ids()]
            layers, data = self.store.layers(), self.tables.names()
            facts = {"objects": [{"id": o["id"], "type": o.get("type"), "name": o.get("name"), "origin": o.get("origin")} for o in objs],
                     "views": [{k: v["meta"][k] for k in ("id", "dataset", "mode", "n", "title")} for v in self.views.values()],
                     "datasets": [{"name": n, "rows": self.tables.card(n).get("rows")} for n in data], "layers": layers}
            text = (f"На сцені об'єктів: {len(objs)}" + (f" ({', '.join(o['id'] + (' «' + o['name'] + '»' if o.get('name') else '') for o in objs)})" if objs else "")
                    + f", відображень даних: {len(self.views)}, наборів даних: {len(data)}" + (f" ({', '.join(data)})" if data else "")
                    + f", шари: {', '.join(l['name'] + ' — ' + str(l['count']) for l in layers) or 'немає'}.")
            return {"text": text, "facts": facts}
        if isinstance(target, str) and (self.store.has(target) or target in self._refs):
            obj = self.store.get(target) if self.store.has(target) else None
            d = describe_geom(obj.geom if obj else self._refs[target], name=(obj.name if obj else None) or target, gazetteer=self.gaz, store=self.store)
            return {"text": d["text"], "facts": {"id": target, **({"origin": obj.origin, "kind": obj.kind} if obj else {}), **d["facts"]}}
        if isinstance(target, str) and self.tables.has(target):
            card = self._card(target)
            cols = card.get("columns", [])
            text = f"Набір даних {target}: {card.get('rows')} рядків, {len(cols)} колонок"
            if card.get("time_range"):
                text += f", час ({card.get('time_column')}) від {card['time_range'][0]} до {card['time_range'][1]}"
            cats = [c["name"] for c in cols if c.get("role") == "category"]
            meas = [c["name"] for c in cols if c.get("role") == "measure"]
            text += (f"; категорії: {', '.join(cats)}" if cats else "") + (f"; міри: {', '.join(meas)}" if meas else "") + "."
            return {"text": text, "facts": card}
        raise NotFound(f"ціль {target!r} не знайдено: об'єкти {', '.join(self.store.ids()) or '—'}; "
                         f"набори даних {', '.join(self.tables.names()) or '—'}; або 'scene'")

    def show(self, targets, mode="auto", within=None, where=None, time_from=None, time_to=None, cell_m=None, measure=None, agg="count",
             columns=None, title=None) -> dict:
        if mode not in ("auto", "points", "grid", "density"):
            raise ValueError(f"невідомий mode={mode!r}; доступні: auto, points, grid, density")
        targets = [targets] if isinstance(targets, str) else list(targets or [])
        unknown = [t for t in targets if not (self.store.has(t) or self.tables.has(t))]
        if unknown or not targets:
            raise NotFound(f"невідомі цілі {unknown}: потрібні id об'єктів ({', '.join(self.store.ids()) or '—'}) "
                             f"або назви наборів даних ({', '.join(self.tables.names()) or '—'})")
        shown, views = [], []
        for t in targets:
            if self.store.has(t):
                self.store.get(t).shown = True
                shown.append(t)
            else:
                views.append(self._make_view(t, mode, self._zone(within, None, None), where, time_from, time_to, cell_m, measure, agg, columns, title))
        self._bump += 1
        out = {"shown": shown, "views": views}
        if os.environ.get("GEO_MAP_URL"):
            out["url"] = os.environ["GEO_MAP_URL"]
        return out

    def _make_view(self, name, mode, zone, where, time_from, time_to, cell_m, measure, agg, columns, title) -> dict:
        f = dict(where=where, time_from=time_from, time_to=time_to, zone=zone)
        n = self.tables.count(name, **f)
        if n == 0:
            raise ValueError(f"у наборі {name} за цими фільтрами немає рядків — показувати нічого")
        if mode == "auto":
            mode = "points" if n <= AUTO_POINTS_MAX else "density"
        vmax = cell = None
        if mode == "density":
            d = self.tables.density_png(name, **f)
            body, media, bounds, vmax = d["png"], "image/png", d["bounds"], d.get("max")
        elif mode == "grid":
            g = self.tables.grid(name, cell_m=cell_m, measure=measure, agg=agg, **f)
            cells = g["cells"]
            feats = [{"type": "Feature", "properties": {"value": c["value"], "count": c["count"]},
                      "geometry": {"type": "Polygon", "coordinates": [[[c["bounds"][0], c["bounds"][1]], [c["bounds"][2], c["bounds"][1]],
                                                                        [c["bounds"][2], c["bounds"][3]], [c["bounds"][0], c["bounds"][3]],
                                                                        [c["bounds"][0], c["bounds"][1]]]]}} for c in cells]
            bounds = [min(c["bounds"][0] for c in cells), min(c["bounds"][1] for c in cells),
                      max(c["bounds"][2] for c in cells), max(c["bounds"][3] for c in cells)] if cells else None
            vmax, cell = g.get("max"), g.get("cell_m")
            body, media = json.dumps(clean({"type": "FeatureCollection", "features": feats}), ensure_ascii=False).encode(), "application/geo+json"
        else:
            p = self.tables.points(name, limit=AUTO_POINTS_MAX, columns=columns, **f)
            lon, lat, rows = np.asarray(p["lon"], float), np.asarray(p["lat"], float), p.get("rows") or []
            feats = [{"type": "Feature", "properties": rows[i] if i < len(rows) else {},
                      "geometry": {"type": "Point", "coordinates": [lon[i], lat[i]]}} for i in range(len(lon))]
            bounds = [lon.min(), lat.min(), lon.max(), lat.max()] if len(lon) else None
            body, media = json.dumps(clean({"type": "FeatureCollection", "features": feats}), ensure_ascii=False).encode(), "application/geo+json"
        if bounds is None or not np.all(np.isfinite(np.asarray(bounds, float))):
            raise ValueError(f"у відібраних рядках набору {name} немає координат — показувати нічого")
        self._view_n += 1
        vid = f"v{self._view_n}"
        meta = {"id": vid, "dataset": name, "mode": mode, "n": n, "bounds": bounds, "title": title or f"{name}: {mode}",
                "url": f"/api/geo/view/{vid}.{'png' if mode == 'density' else 'geojson'}", "max": vmax, "cell_m": cell}
        self.views[vid] = {"meta": meta, "body": body, "media": media}
        while len(self.views) > MAX_VIEWS:
            self.views.pop(next(iter(self.views)))
        return meta

    @staticmethod
    def _data_path(path, write: bool = False) -> str:
        """Шлях файлу в теці даних GEO_LOAD_DIR (відносний — від неї). Без змінної читати можна з домашньої теки, а писати — ніде."""
        base = os.environ.get("GEO_LOAD_DIR")
        if write and not base:
            raise ValueError("запис файлів вимкнено: на сервері не задано GEO_LOAD_DIR — теку даних")
        root = os.path.realpath(os.path.expanduser(base or "~"))
        p = os.path.realpath(os.path.join(root, os.path.expanduser(str(path))) if base else os.path.expanduser(str(path)))
        if not p.startswith(root + os.sep):
            raise ValueError(f"файл має лежати в теці даних сервера ({base})" if base else "файл має лежати в домашній теці користувача")
        return p

    def load(self, path, name=None) -> dict:
        p = self._data_path(path)
        if not os.path.isfile(p):
            raise NotFound(f"файл не знайдено: {path}")
        card = self.tables.load(p, name=name)
        self._bump += 1
        return self._card(card["name"])

    # ---------------- шари місцевості району (geo/layers) ----------------

    def _region_geom(self, target, polygon=False):
        r = R.require()
        g = self._zone(target, None, None) if polygon else self._geom(target)
        p = g.representative_point()
        r.check(p.x, p.y)
        return r, g

    def info(self) -> dict:
        r = R.current()
        reg = r.info() if r else None
        if reg and reg.get("tiles"):
            reg["tiles"] = len(reg["tiles"])     # кількість тайлів 1°, а не список кутів
        for l in (reg or {}).get("layers", []):   # атрибути й часті значення — з даних, щоб опис не розходився з ними
            if l["present"] and l["name"] in VECTOR_LAYERS:
                l["attributes"] = vector.attributes(r, l["name"])
        return {"region": reg, "tools": list(TOOLS),
                "datasets": [{"name": d["name"], "rows": d.get("rows"), "time_range": d.get("time_range"),
                              "columns": [{"name": c["name"], "role": c.get("role")} for c in d.get("columns") or []]}
                             for d in map(self.tables.card, self.tables.names())],
                "objects": [{k: o.get(k) for k in ("id", "name", "kind", "type", "area_km2", "length_km")}
                            for o in map(self.store.summary, self.store.ids())],
                "layers": self.store.layers()}

    def terrain(self, target, aspects=None) -> dict:
        from .layers import cover, hydro, landform, soil
        r, g = self._region_geom(target)
        aspects = [aspects] if isinstance(aspects, str) else aspects
        if set(aspects or ()) - set(ASPECTS):
            raise ValueError(f"невідомі aspects {sorted(set(aspects) - set(ASPECTS))}; доступні: {', '.join(ASPECTS)}")
        todo = aspects or [a for a, need in ASPECTS.items() if any(r.has(l) for l in need)]
        polygonal = g.geom_type in ("Polygon", "MultiPolygon")
        strip = g if polygonal else ops.buffer_m(g, ROADS_STRIP_M)

        def water():
            if "LineString" in g.geom_type:
                return {"crossings": hydro.crossings(r, g)[:30], "sources": [r.source("water")]}
            return {**hydro.describe(r, strip), **({} if polygonal else {"strip_m": ROADS_STRIP_M})}

        parts = {"cover": lambda: cover.composition(r, g), "relief": lambda: landform.describe(r, g), "water": water,
                 "soil": lambda: soil.composition(r, g), "roads": lambda: self._roads(r, strip, polygonal)}
        out = {"target": target if isinstance(target, str) else None, "type": g.geom_type}
        for a in todo:
            try:
                out[a] = parts[a]()
            except R.LayerMissing as e:
                out[a] = {"missing": str(e)}
            except Exception as e:  # noqa: BLE001 — одна частина не повинна зривати решту відповіді
                out[a] = {"error": f"{type(e).__name__}: {e}"}
        # усе пораховане можна дістати — готові аргументи для find (і collect), перетини — посилання «<лінія>@<м>»
        zone = {"within": target} if polygonal else {"near": target, "radius_m": ROADS_STRIP_M}
        hint = lambda src, *w: {"source": src, **zone, "where": [{"column": c, "op": "eq", "value": v} for c, v in w]}
        w, rd = out.get("water"), out.get("roads")
        if isinstance(w, dict) and isinstance(w.get("crossings"), list):
            lid = self._line_id(target, g)
            for c in w["crossings"]:
                c["ref"] = f"{lid}@{c['dist_m']}"
        if isinstance(w, dict) and isinstance(w.get("rivers"), list):
            for v in w["rivers"]:
                v["find"] = hint("water", ("name", v["name"]), ("class", v["class"]))
        if isinstance(w, dict) and isinstance(w.get("bridges"), int):
            # why: словник «міст»/«брід» охоплює всі значення тегу (viaduct, trestle…), а не лише yes — як і лічильник
            w["find"] = {"bridges": hint("roads", ("class", "міст")), "fords": [hint("roads", ("class", "брід")), hint("water", ("class", "брід"))]}
        if isinstance(rd, dict) and isinstance(rd.get("bridges"), int):
            rd["find"] = {"bridges": hint("roads", ("class", "міст"))}
        return out

    def _roads(self, r, zone, polygonal) -> dict:
        from .layers import vector
        by, bridges = {}, 0
        for g, p in vector.query(r, "roads", geom=zone):
            c = by.setdefault(p.get("class") or "інше", {"class": p.get("class") or "інше", "count": 0, "length_km": 0.0})
            c["count"] += 1
            c["length_km"] += ops.length_m(g.intersection(zone)) / 1000
            bridges += p.get("bridge") not in (None, "no")
        classes = sorted(by.values(), key=lambda c: -c["length_km"])
        out = {"count": sum(c["count"] for c in classes), "length_km": sum(c["length_km"] for c in classes),
               "classes": classes[:10], "bridges": bridges, "sources": [r.source("roads")]}
        return out if polygonal else {**out, "strip_m": ROADS_STRIP_M}

    def select(self, within, cover=None, slope_min_pct=None, slope_max_pct=None, canopy_min_m=None, canopy_max_m=None,
               road_dist_min_m=None, road_dist_max_m=None, water_dist_min_m=None, water_dist_max_m=None, landform=None,
               elev_min_m=None, elev_max_m=None, aspect=None, min_area_m2=10000, name=None) -> dict:
        from .layers import select as S
        r, zone = self._region_geom(within, polygon=True)
        res = S.find(r, zone, cover=[cover] if isinstance(cover, (str, int)) else cover,
                     slope_min_pct=slope_min_pct, slope_max_pct=slope_max_pct, canopy_min_m=canopy_min_m, canopy_max_m=canopy_max_m,
                     road_dist_min_m=road_dist_min_m, road_dist_max_m=road_dist_max_m, water_dist_min_m=water_dist_min_m,
                     water_dist_max_m=water_dist_max_m, landform=[landform] if isinstance(landform, str) else landform,
                     elev_min_m=elev_min_m, elev_max_m=elev_max_m, aspect=[aspect] if isinstance(aspect, str) else aspect,
                     min_area_m2=float(min_area_m2))
        g = res.pop("geometry", None)
        if g is None or g.is_empty:
            return {"id": None, **res, "note": "ділянок за цією умовою в зоні немає"}
        obj = self._put(g, name=name or "ділянки за умовою", kind="select", origin=f"select({within}: {res.get('conditions')})")
        ps = parts(self.store.get(obj["id"]).geom)
        largest = [{"ref": f"{obj['id']}/{k}", "area_km2": round(ops.measure(p)["area_m2"] / 1e6, 3)} for k, p in enumerate(ps[:5], 1)]
        return {"id": obj["id"], **res, "parts": len(ps), "largest": largest, "warnings": obj["warnings"]}

    def features(self, within, kind, limit=20, name=None) -> dict:
        from .layers import hydro, landform
        names = {"ridge": "гребені", "valley": "долини", "peak": "вершини", "steep": "круті схили", "flat": "рівні ділянки",
                 "drainage": "лінії стоку"}
        if kind not in names:
            raise ValueError(f"невідомий kind={kind!r}; доступні: {', '.join(names)}")
        r, zone = self._region_geom(within, polygon=True)
        limit = max(1, min(int(limit), 200))
        items = hydro.drainage(r, zone, limit=limit) if kind == "drainage" else landform.features(r, zone, kind, limit=limit)
        out = {"kind": kind, "count": len(items), "truncated": len(items) >= limit,
               "top": [{"name": i.get("name"), **(i.get("props") or {})} for i in items[:5]], "sources": [r.source("dem")]}
        if not items:
            return {"id": None, **out, "note": f"{names[kind]} у зоні не знайдено"}
        from shapely.geometry import MultiLineString, MultiPoint
        geoms = [i["geometry"] for i in items]
        if kind == "peak":      # MultiPoint зберігає порядок items (за виступністю) = порядок parts()
            union = MultiPoint(geoms)
        elif kind == "drainage":  # без вузлування: unary_union розрізав би лінії стоку в місцях злиття
            union = MultiLineString([q for g in geoms for q in getattr(g, "geoms", [g])])
        else:
            union = unary_union(geoms)
        obj = self._put(union, name=name or names[kind], kind=kind, origin=f"features({kind} у {within})")
        ps = parts(self.store.get(obj["id"]).geom)
        for t, i in zip(out["top"], items):   # ref — частина, що містить / найближча до елемента
            rp = i["geometry"].representative_point()
            t["ref"] = f"{obj['id']}/{min(range(len(ps)), key=lambda k: ps[k].distance(rp)) + 1}"
        return {"id": obj["id"], **out}

    def visibility(self, observer, range_m=3000, observer_height_m=1.7, target_height_m=2.0, vegetation=True, name=None) -> dict:
        from .layers import visibility as V
        r = R.require()
        lon, lat = self._loc(observer)
        r.check(lon, lat)
        if not 0 < float(range_m) <= 20000:
            raise ValueError("range_m має бути в межах 1–20000 м")
        res = V.viewshed(r, lon, lat, float(range_m), float(observer_height_m), float(target_height_m), bool(vegetation))
        g = res.pop("geometry", None)
        if isinstance(observer, str) and self.store.has(observer) and self.store.get(observer).geom.geom_type == "Point":
            obs = observer
        else:
            obs = self._put(Point(lon, lat), name="точка спостереження", kind="point", origin=f"visibility(h={observer_height_m:g} м)")["id"]
        zone = None
        if g is not None and not g.is_empty:
            zone = self._put(g, name=name or "зона видимості", kind="visibility", origin=f"visibility({obs}, r={float(range_m):g} м)")["id"]
        return {"zone": zone, "observer": obs, **res}

    def sightline(self, a, b, observer_height_m=1.7, target_height_m=2.0, vegetation=True) -> dict:
        from .layers import visibility as V
        r = R.require()
        pa, pb = self._loc(a), self._loc(b)
        for p in (pa, pb):
            r.check(*p)
        return V.line_of_sight(r, pa, pb, float(observer_height_m), float(target_height_m), bool(vegetation))

    def _line_id(self, target, g) -> str:
        """id лінії сцени для посилань «<id>@<м>»: сама ціль, якщо це об'єкт-лінія сцени, інакше лінію кладемо на сцену."""
        if isinstance(target, str) and self.store.has(target.strip()):
            return target.strip()
        return self._put(g, name="лінія профілю", kind="line", origin=f"profile({target})")["id"]

    def profile(self, target, n=50) -> dict:
        from .layers import hydro, landform
        r, g = self._region_geom(target)
        if "LineString" not in g.geom_type:
            raise ValueError(f"profile: потрібна лінія (id об'єкта-лінії), а {target!r} — {g.geom_type}")
        out = landform.profile(r, g, max(2, min(int(n), 200)))
        if r.has("water"):
            out["crossings"] = hydro.crossings(r, g)[:30]
        lid = self._line_id(target, g)
        for p in out["key_points"] + out.get("crossings", []):
            p["ref"] = f"{lid}@{p['dist_m']}"
        return {"line": lid, **out, "overlays": self._overlays(lid, g)}

    def route(self, a, b, mode="drive", name=None, via=None, avoid=None) -> dict:
        from .layers import roads
        r = R.require()
        stops = [a, *([via] if isinstance(via, str) else via or []), b]
        pts = [self._loc(x) for x in stops]
        for p in pts:
            r.check(*p)
        zone = None
        if avoid:
            avoid = [avoid] if isinstance(avoid, str) else list(avoid)
            gs = [self._geom(x) for x in avoid]
            flat = [x for x, g in zip(avoid, gs) if g.geom_type not in ("Polygon", "MultiPolygon")]
            if flat:
                raise ValueError(f"avoid — лише зони (полігони); {flat} не полігон: зробіть geo_derive buffer і передайте його id")
            zone = unary_union(gs)
            inside = [x for x, p in zip(stops, pts) if zone.covers(Point(p))]
            if inside:
                raise ValueError(f"{inside} лежить у зоні обходу — маршрут туди не прокласти; приберіть точку або зону")
        legs = [roads.route(r, p, q, mode, avoid=zone) for p, q in zip(pts, pts[1:])]
        coords = [c for i, leg in enumerate(legs) for c in list(leg["geometry"].coords)[1 if i else 0:]]
        by = {}
        for leg in legs:
            for c in leg["classes"]:
                by[c["class"]] = by.get(c["class"], 0.0) + c["km"]
        origin = f"route({a} → {b}, {mode}" + (f", через {stops[1:-1]}" if len(stops) > 2 else "") + (f", в обхід {avoid}" if zone else "") + ")"
        obj = self._put(LineString(coords), name=name or "маршрут дорогами", kind="route", origin=origin)
        return {"id": obj["id"], "length_km": obj.get("length_km"), "mode": mode, "straight_m": round(ops.distance_m(Point(pts[0]), Point(pts[-1]))),
                "snap_m": [legs[0]["snap_m"][0], *(leg["snap_m"][1] for leg in legs)],
                "classes": [{"class": c, "km": round(km, 2)} for c, km in sorted(by.items(), key=lambda kv: -kv[1])],
                "bridges": sum(leg["bridges"] for leg in legs), **({"via": stops[1:-1]} if len(stops) > 2 else {}),
                **({"avoid": avoid} if zone else {}), "sources": [r.source("roads")]}

    OVERLAY_TOL_M = 10.0   # лінійні об'єкти, що лежать на лінії (шматки того самого маршруту), шукаємо в цій смузі

    def _overlays(self, lid, g, limit=10) -> list:
        """На яких метрах лінії вона йде всередині інших об'єктів сцени (зони, шматки маршрутів). Відстані — як у samples:
        уздовж частин лінії без проміжків між ними. Об'єкт, що покриває майже всю лінію (сам маршрут для свого шматка), не показуємо."""
        import shapely
        to_m, _ = ops.local_proj(g)
        lm = to_m(g)
        total, out = lm.length, []
        for oid in self.store.ids():
            o = self.store.get(oid)
            if oid == lid or o.geom.geom_type.endswith("Point"):
                continue
            om = to_m(o.geom)
            zone = om if om.geom_type.endswith("Polygon") else om.buffer(self.OVERLAY_TOL_M)
            if not lm.intersects(zone):
                continue
            iv = []
            for piece in shapely.get_parts(lm.intersection(zone)):
                if "Line" not in piece.geom_type or piece.length < 20:
                    continue
                cs = shapely.get_coordinates(piece)
                a, b = sorted((lm.project(Point(cs[0])), lm.project(Point(cs[-1]))))
                if iv and a - iv[-1][1] < 1:
                    iv[-1][1] = max(iv[-1][1], b)
                else:
                    iv.append([a, b])
            iv.sort()
            km = sum(b - a for a, b in iv)
            if not iv or km >= 0.98 * total:
                continue
            out.append({"ref": oid, "name": o.name or o.kind or oid, "color": o.color, "km": round(km / 1000, 2),
                        "intervals": [[round(a), round(b)] for a, b in iv]})
        return sorted(out, key=lambda x: -x["km"])[:limit]

    # ---------------- збирання, вибір частин, видалення ----------------

    def collect(self, refs=None, source=None, within=None, near=None, radius_m=None, where=None, limit=5000, name=None,
                as_points=False) -> dict:
        """Зібрати в ОДИН об'єкт сцени: список посилань refs (будь-які з граматики _resolve) АБО результат пошуку в шарі
        (source + within/near/radius_m + where, як у find). Повертає summary об'єкта + count + parts."""
        import shapely
        if (refs is None) == (source is None):
            raise ValueError("collect: передайте рівно одне — refs (список посилань) або source (шар / набір даних)")
        limit = max(1, int(limit))
        if refs is not None:
            refs = [refs] if isinstance(refs, str) else list(refs)
            geoms, origin = [self._geom(x) for x in refs[:limit]], f"collect({len(refs)} посилань)"
            count, total = len(geoms), len(refs)
        else:
            if within is not None:
                zone = self._geom(within)
            elif near is not None and radius_m and radius_m > 0:
                zone = ops.buffer_m(self._geom(near), float(radius_m))
            else:
                raise ValueError("collect з source: потрібен within (id зони) або near разом із radius_m > 0")
            r = R.current()
            total = None
            if r is not None and source in VECTOR_LAYERS and r.has(source):
                _check_where(where)
                rows = vector.query(r, source, geom=zone)
            elif source in {l["name"] for l in self.store.layers()}:
                _check_where(where)
                rows = [(h["geom"], h["props"]) for h in self.store.query_layer(source, geom=zone)]
            elif self.tables.has(source):
                if zone.geom_type not in ("Polygon", "MultiPolygon"):
                    raise ValueError(f"within={within!r} — не полігон; для набору даних потрібна площинна зона")
                p = self.tables.points(source, where=where, zone=zone, limit=limit)   # понад limit — рівномірне проріджування
                rows, where, total = [(g, {}) for g in shapely.points(p["lon"], p["lat"])], None, p["n_total"]
            else:
                raise NotFound(self._unknown_source(source))
            hits = [g for g, props in rows if _props_match(props, where)]
            total = len(hits) if total is None else total
            geoms, count = hits[:limit], min(len(hits), limit)
            origin = f"collect({source}" + (f" у {within}" if within is not None else f" ≤{radius_m:g} м від {near}") + (f", {where}" if where else "") + ")"
        if not geoms:
            return {"empty": True, "count": 0}
        flat = shapely.get_parts(np.array(geoms, dtype=object))
        while (multi := shapely.get_type_id(flat) >= 4).any():   # GeometryCollection / Multi* усередині — розгортаємо до простих
            flat = np.concatenate([flat[~multi], shapely.get_parts(flat[multi])])
        if as_points:   # «точка на кожному»: внутрішня точка полігону, середина лінії — один мультиточковий об'єкт
            flat = np.array([g if g.geom_type == "Point" else g.interpolate(0.5, normalized=True) if "Line" in g.geom_type
                             else g.representative_point() for g in flat], dtype=object)
        dims = set(shapely.get_dimensions(flat).tolist())
        if len(dims) > 1:
            raise ValueError("collect: у виборі змішано точки, лінії й полігони — один об'єкт може бути лише одного виду; "
                             "зберіть окремо: collect для точок, для ліній і для полігонів (where за class або окремі refs)")
        make = {0: shapely.multipoints, 1: shapely.multilinestrings, 2: shapely.multipolygons}[dims.pop()]
        out = self._put(make(flat), name=name, kind="collect", origin=origin)
        return {**out, "count": count, "total": total, "truncated": total > count}

    def pick(self, of, rank="largest", n=1, near=None, name=None) -> dict:
        """Обрати n частин мультиоб'єкта of: rank ∈ largest|smallest|longest|highest|lowest|nearest (nearest потребує near).
        Повертає новий об'єкт (або точку/лінію) + метрики обраних частин і їхні посилання «of/k»."""
        import shapely
        ranks = ("largest", "smallest", "longest", "highest", "lowest", "nearest")
        if rank not in ranks:
            raise ValueError(f"невідомий rank={rank!r}; доступні: {', '.join(ranks)}")
        g = self._geom(of)
        ps = parts(g)
        arr = np.array(ps, dtype=object)
        dim = int(shapely.get_dimensions(arr).max())
        if rank in ("largest", "smallest", "longest"):
            if dim == 0:
                raise ValueError(f"{of} — точки: для них rank highest | lowest | nearest")
            key = "area_m2" if dim == 2 and rank != "longest" else "length_m"
            vals = np.array([ops.area_m2(p) if key == "area_m2" else ops.length_m(p) for p in ps])
        elif rank == "nearest":
            if near is None:
                raise ValueError("rank=nearest: потрібен near (місце або id об'єкта)")
            ng = self._geom(near)
            to_m, _ = ops.local_proj(shapely.union_all([g.envelope, ng.envelope]))
            key, vals = "distance_m", shapely.distance(to_m(ng), to_m(arr))
        else:
            vals, key = self._part_elevations(arr, rank == "highest"), "elevation_m"
        sign = -1 if rank in ("largest", "longest", "highest") else 1
        order = sorted((i for i in range(len(ps)) if np.isfinite(vals[i])), key=lambda i: sign * vals[i])
        if not order:
            raise ValueError(f"для частин {of} немає значення {key} (поза шаром рельєфу?)")
        chosen = order[:max(1, int(n))]
        geom = ps[chosen[0]] if len(chosen) == 1 else type(g)([ps[i] for i in chosen])
        out = self._put(geom, name=name, kind="pick", origin=f"pick({rank} {len(chosen)} з {of})")
        return {**out, "rank": rank, "of_parts": len(ps), "picked": [{"ref": f"{of}/{i + 1}", key: float(vals[i])} for i in chosen]}

    def _part_elevations(self, arr, highest: bool) -> np.ndarray:
        """Висота кожної частини: точки — у точці; лінії/полігони — max (highest) чи min усередині, одне вікно DEM на всі частини."""
        import shapely
        from rasterio.features import rasterize
        from shapely.geometry import mapping
        from .layers import raster
        r = R.require()
        pts = shapely.get_type_id(arr) == 0
        vals = np.full(len(arr), np.nan)
        if pts.any():
            vals[pts] = raster.sample(r, "dem", shapely.get_x(arr[pts]), shapely.get_y(arr[pts]))
        idx = np.flatnonzero(~pts)
        if len(idx):
            win = raster.read_geom(r, "dem", shapely.union_all(arr[idx]).envelope, pad_m=50)
            # частини не перетинаються, тож одна мітка на клітину; лінії — усі клітини, яких торкаються
            lab = rasterize([(mapping(arr[i]), i + 1) for i in idx], out_shape=win.shape, transform=win.transform, fill=0,
                            all_touched=bool((shapely.get_dimensions(arr[idx]) < 2).any()), dtype=np.int32)
            ok = (lab > 0) & np.isfinite(win.data)
            agg = np.full(len(arr) + 1, -np.inf if highest else np.inf)
            (np.maximum if highest else np.minimum).at(agg, lab[ok], win.data[ok])
            vals[idx] = np.where(np.isfinite(agg[idx + 1]), agg[idx + 1], np.nan)
            small = idx[np.isnan(vals[idx])]   # частина менша за клітину — висота в її точці
            if len(small):
                rp = shapely.point_on_surface(arr[small])
                vals[small] = raster.sample(r, "dem", shapely.get_x(rp), shapely.get_y(rp))
        return vals

    def remove(self, targets=None, keep=None, all=False, include_user=False) -> dict:
        """Видалити об'єкти сцени: targets — список id; keep — видалити все, крім цих; all — усе створене асистентом.
        Об'єкти користувача (props.by == "ui") видаляються лише, якщо їх названо в targets. Повертає removed / kept_user."""
        modes = sum(x is not None and x is not False for x in (targets, keep, all))
        if modes != 1:
            raise ValueError("задай рівно одне: targets (які видалити), keep (що залишити) або all=true (усе створене асистентом)")
        as_list = lambda v: [v] if isinstance(v, str) else list(v or [])
        removed, kept_user, not_found = [], [], []
        if targets is not None:
            for t in as_list(targets):
                if t in self.views:
                    del self.views[t]
                    self._bump += 1
                elif self.store.has(t):
                    self.store.delete(t)   # названо прямо — видаляємо й об'єкт користувача
                else:
                    not_found.append(t)
                    continue
                removed.append(t)
        else:
            keep = set(as_list(keep))
            not_found = [k for k in keep if not (self.store.has(k) or k in self.views)]
            for i in self.store.ids():
                if i in keep:
                    continue
                if self.store.get(i).props.get("by") == "ui" and not include_user:   # include_user — лише на пряме прохання
                    kept_user.append(i)
                else:
                    self.store.delete(i)
                    removed.append(i)
            # відображення даних (v1…) прибираються лише за прямим id у targets
        return {"removed": removed, "kept_user": kept_user, "not_found": not_found}

    # ---------------- обмін геометрією з іншими агентами ----------------

    def add(self, geojson=None, path=None, name=None) -> dict:
        """Покласти на сцену свій GeoJSON: геометрію, Feature або FeatureCollection (кожен об'єкт окремо), або файл .geojson
        із теки даних (path). name — назва для одного об'єкта; інакше назви беруться з properties.name."""
        if (geojson is None) == (path is None):
            raise ValueError("add: передайте рівно одне — geojson або path")
        src = "geojson"
        if path is not None:
            p = self._data_path(path)
            if not os.path.isfile(p):
                raise NotFound(f"файл не знайдено: {path}")
            if os.path.getsize(p) > MAX_ADD_BYTES:
                raise ValueError(f"файл більший за {MAX_ADD_BYTES // 1_000_000} МБ")
            with open(p, encoding="utf-8") as f:
                geojson, src = json.load(f), os.path.basename(p)
        if isinstance(geojson, str):
            geojson = json.loads(geojson)
        if not isinstance(geojson, dict):
            raise ValueError("geojson має бути об'єктом GeoJSON: геометрія, Feature або FeatureCollection")
        t = geojson.get("type")
        feats = geojson.get("features") if t == "FeatureCollection" else [geojson if t == "Feature" else {"geometry": geojson}]
        if not isinstance(feats, list) or not feats:
            raise ValueError("у FeatureCollection немає об'єктів")
        if len(feats) > MAX_ADD:
            raise ValueError(f"за раз — до {MAX_ADD} об'єктів, а тут {len(feats)}")
        todo = []   # спершу читаємо все: зіпсований об'єкт посередині не лишає півнабору на сцені
        for i, f in enumerate(feats, 1):
            g = f.get("geometry") if isinstance(f, dict) else None
            try:
                geom = to_shape(g)
            except Exception as e:  # noqa: BLE001 — shapely кидає різне на зіпсований GeoJSON
                raise ValueError(f"об'єкт {i}: не вдалося прочитати geometry ({type(e).__name__}: {e})") from None
            if geom.is_empty:
                raise ValueError(f"об'єкт {i}: порожня геометрія")
            b = geom.bounds
            if not (-180 <= b[0] <= b[2] <= 180 and -90 <= b[1] <= b[3] <= 90):
                raise ValueError(f"об'єкт {i}: координати поза [-180, 180] × [-90, 90] — потрібні WGS84 у порядку [lon, lat]")
            props = f.get("properties") or {}
            todo.append((geom, name if name and len(feats) == 1 else props.get("name") or (f"{name} {i}" if name else None), props.get("kind")))
        added = []
        for geom, nm, kind in todo:
            o = self._put(geom, name=nm, kind=kind or "add", origin=f"add({src})")
            added.append({k: o.get(k) for k in ("id", "name", "type", "area_km2", "length_km", "parts", "warnings") if o.get(k)})
        return {"added": added, "count": len(added)}

    def export(self, targets, path=None, simplify_m=None) -> dict:
        """Віддати об'єкти за посиланнями як GeoJSON FeatureCollection: у відповідь (до MAX_EXPORT_VERTICES вершин) або у файл
        .geojson у теці даних (path). simplify_m — спрощення в метрах."""
        targets = [targets] if isinstance(targets, str) else list(targets or [])
        if not targets:
            raise ValueError("export: потрібен targets — id об'єктів чи інші посилання")
        feats, n = [], 0
        for t in targets:
            g = self._resolve(t)
            if g is None:
                raise NotFound(f"об'єкт {t!r} не знайдено; об'єкти сцени: {', '.join(self.store.ids()) or '—'}")
            if simplify_m:
                to_m, to_deg = ops.local_proj(g)
                g = to_deg(to_m(g).simplify(float(simplify_m)))
            n += int(shapely.get_num_coordinates(g))
            o = self.store.get(t) if self.store.has(t) else None
            props = {"id": t, "name": o.name if o else None, "kind": o.kind if o else None, "origin": o.origin if o else None}
            feats.append({"type": "Feature", "properties": props, "geometry": mapping(g)})
        fc = {"type": "FeatureCollection", "features": feats}
        if path is None:
            if n > MAX_EXPORT_VERTICES:
                raise ValueError(f"у відповідь — до {MAX_EXPORT_VERTICES} вершин, а тут {n}: задайте simplify_m або path")
            return {"geojson": fc, "count": len(feats), "vertices": n}
        p = self._data_path(path, write=True)
        if not p.endswith(".geojson"):
            raise ValueError("path має закінчуватися на .geojson")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(clean(fc), f, ensure_ascii=False)
        return {"path": str(path), "count": len(feats), "vertices": n}

    # ---------------- HTTP-допоміжні (сцена для UI) ----------------

    def scene(self) -> dict:
        with self._lock:
            return clean({"version": self.version, "step_n": self._step_n, "objects": [self.store.summary(i) for i in self.store.ids()],
                          "views": [v["meta"] for v in self.views.values()], "datasets": [self._card(n) for n in self.tables.names()],
                          "layers": self.store.layers()})

    def objects_geojson(self) -> dict:
        with self._lock:
            return clean(self.store.feature_collection())

    def add_object(self, geometry, name=None, kind=None, origin=None, id=None, by="ui") -> dict:
        with self._lock:
            geom, warnings = ops.validate(to_shape(geometry))
            if geom.is_empty:
                raise ValueError("порожня геометрія")
            obj = self.store.put(geom, name=name, kind=kind, origin=origin or "зовнішній об'єкт", id=id, props={"by": by})
            return clean({**self.store.summary(obj.id), "warnings": warnings})

    def delete_object(self, id) -> None:
        with self._lock:
            self.store.get(id)
            self.store.delete(id)

    def delete_view(self, id) -> None:
        with self._lock:
            del self.views[id]
            self._bump += 1

    def clear(self) -> None:
        with self._lock:
            self.store.clear()
            self.views.clear()
            self._bump += 1

    def view(self, id) -> dict:
        with self._lock:
            return self.views[id]
