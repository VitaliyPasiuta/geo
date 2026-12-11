"""MCP-сервер геомодуля — єдине джерело схем і описів інструментів geo_*.

Два режими:
  GEO_API_URL задано → інструменти йдуть HTTP-запитом на запущений сервер (/api/geo/call/*), сцену видно в браузері;
  не задано          → ядро (GeoService) у цьому ж процесі, сервер не потрібен.
Запуск: python -m geo.mcp_server            (stdio)
        python -m geo.mcp_server --http 8011 (streamable HTTP, адреса http://127.0.0.1:8011/mcp)
        geo-mcp [--http PORT]                (те саме після pip install)
Район — GEO_REGION_DIR (тека з region.json); без нього працюють сцена, довідник і набори даних, але не шари місцевості.
Сцена: по HTTP у кожного MCP-сеансу (заголовок mcp-session-id) своя; у stdio — одна на процес, або GEO_SESSION.
Доступ: GEO_TOKEN задано → HTTP-вхід вимагає Authorization: Bearer <токен>; без токена сервер слухає лише 127.0.0.1.
"""
from __future__ import annotations
import argparse
import contextvars
import os
import threading
from typing import Literal, Optional, Union
from urllib.parse import quote
import httpx
from mcp.server.mcpserver import MCPServer   # mcp >= 2.0 (у 1.x це був mcp.server.fastmcp.FastMCP)
from . import access
from .service import GeoService, TOOLS

TOOL_NAMES = tuple("geo_" + t for t in TOOLS)
Ref = Union[str, list[float]]     # місце: назва | id об'єкта | ref кандидата | [lon, lat]
INSTRUCTIONS = (
    "Геомодуль: місця, об'єкти на сцені, набори даних і шари місцевості району. Почни з geo_info — він каже, який район "
    "підключено, які шари є (з роками), які набори даних і об'єкти вже є. geo_locate знаходить місце за назвою чи координатами; "
    "geo_shape / geo_derive / geo_combine будують об'єкти; geo_relate і geo_find кажуть, що як розташоване і що є в зоні; "
    "geo_terrain описує місцевість (покрив, рельєф, вода, ґрунти, дороги) будь-де в межах району з geo_info; geo_select шукає "
    "ділянки за умовою; geo_features — гребені, балки, вершини, круті схили, лінії стоку; geo_visibility / geo_sightline — видимість; "
    "geo_profile — профіль уздовж лінії; geo_route — маршрут дорогами між двома місцями; geo_load / geo_aggregate працюють з наборами даних; geo_describe описує; geo_show показує на карті. "
    "Передавай назви та id об'єктів, а не координати; відстані в метрах; на неоднозначну назву повертаються кандидати — уточни "
    "в користувача. Відповідаючи про місцевість, називай рік шару з поля sources. "
    "Посилання: усе, що інструмент назвав, передається далі за ref — pg3 (об'єкт сцени), pg3/2 (частина, 1 — найбільша), "
    "ln5@1200 (точка на лінії, м від початку), ln5@1200-3400 (відрізок лінії), roads:308272 (об'єкт шару OSM), place:137 (кандидат geo_locate). "
    "Складання: «далі / ближче N м від X» = geo_select / geo_find / geo_collect → geo_derive buffer → geo_combine difference "
    "або intersection; «найбільша / найвища / найближча частина» = geo_pick; «усі X одним об'єктом» = geo_collect; "
    "міст, брід, покриття — where у geo_find (атрибути — у geo_info). Багато однакових викликів — ознака, що є один на весь набір. "
    "Перш ніж заявити, що умову виконано, перевір geo_relate / geo_terrain; суперечність називай прямо. "
    "Обмін геометрією: geo_add кладе твій GeoJSON на сцену, geo_export віддає об'єкти як GeoJSON. "
    "geo_ask — віддати питання цілком вбудованому агентові модуля (потрібна модель на сервері). "
    "Помилка має поле code (ambiguous, not_found, outside_region, layer_missing, no_region, bad_params, unknown_tool, internal). "
    "Проміжні об'єкти прибирай geo_remove; об'єкти користувача — лише на його прохання.")

_SESSION: contextvars.ContextVar[str] = contextvars.ContextVar("geo_session", default="")


def _session() -> str:
    """Чия сцена: MCP-сеанс поточного HTTP-запиту, інакше GEO_SESSION (порожньо — спільна сцена процесу)."""
    return _SESSION.get() or os.environ.get("GEO_SESSION", "")


async def _bind_session(ctx, call_next):
    """Middleware MCP: id сеансу видає й перевіряє транспорт, тож чужий id підставити не вийде (на відміну від параметра)."""
    headers = getattr(getattr(ctx, "request", None), "headers", None) or {}
    tok = _SESSION.set(headers.get("mcp-session-id", ""))
    try:
        return await call_next(ctx)
    finally:
        _SESSION.reset(tok)

_SVC: Optional[GeoService] = None
_SVC_LOCK = threading.Lock()


def service() -> GeoService:
    """Ядро в цьому процесі (режим без GEO_API_URL)."""
    global _SVC
    with _SVC_LOCK:
        if _SVC is None:
            _SVC = GeoService()
        return _SVC


def _api() -> str:
    return os.environ.get("GEO_API_URL", "").rstrip("/")


def post(path: str, body: dict) -> dict:
    url, sid = _api(), _session()
    try:
        r = httpx.post(f"{url}{path}", json=body, timeout=60, headers=access.headers(), params={"session": sid} if sid else None)
        if r.status_code == 401:
            return {"error": "сервер геомодуля відмовив у доступі", "code": "unauthorized", "hint": f"задайте {access.ENV} — той самий токен, що на сервері"}
        return r.json()
    except httpx.ConnectError:
        return {"error": f"сервер геомодуля не відповідає на {url}", "code": "unavailable",
                "hint": "запустіть сервер або приберіть GEO_API_URL (тоді ядро працює в процесі MCP)"}
    except (httpx.HTTPError, ValueError) as e:
        return {"error": f"запит до сервера не вдався: {type(e).__name__}: {e}", "code": "unavailable"}


def call(tool: str, **params) -> dict:
    params = {k: v for k, v in params.items() if v is not None}
    return post(f"/api/geo/call/{quote(tool)}", params) if _api() else service().call(tool, params, src="mcp", session=_session())


def register_object(geometry: dict, name: Optional[str] = None, kind: Optional[str] = None, origin: Optional[str] = None) -> Optional[str]:
    """Міст для інших MCP-інструментів (маршрут, зона): кладе GeoJSON-геометрію на сцену, повертає id або None."""
    body = {k: v for k, v in {"geometry": geometry, "name": name, "kind": kind, "origin": origin}.items() if v is not None}
    if _api():
        return post("/api/geo/objects", body).get("id")
    return service().session(_session()).add_object(**body, by="mcp")["id"]   # маршрут/зона від інструмента — не об'єкт користувача


def resolve_geometry(svc: GeoService, ref: Ref) -> dict:
    """{"geometry": GeoJSON} місця (id об'єкта, ref, назва, [lon, lat]) або {"error", "candidates"?} — спільне для обох режимів."""
    from shapely.geometry import mapping
    from .service import Ambiguous
    try:
        with svc._lock:
            return {"geometry": mapping(svc._geom(ref))}
    except Ambiguous as e:
        return {**e.payload, "code": "ambiguous"}
    except (KeyError, ValueError) as e:
        return {"error": str(e.args[0]) if e.args else str(e), "code": "not_found" if isinstance(e, KeyError) else "bad_params"}


def geometry(ref: Ref) -> dict:
    """Міст для маршрутизатора: геометрія місця зі сцени (через сервер, якщо задано GEO_API_URL)."""
    return post("/api/geo/geometry", {"ref": ref}) if _api() else resolve_geometry(service().session(_session()), ref)


def register(mcp: MCPServer) -> None:
    @mcp.tool()
    def geo_info() -> dict:
        """Що вміє модуль зараз: підключений район (назва, рамка, шари з джерелом, роком і роздільністю; у векторних шарів —
        attributes: атрибути з до 5 найчастішими значеннями, ними фільтрує where у geo_find), інструменти, завантажені набори даних (колонки з ролями), об'єкти на сцені та шари карти. Викликай першим у новій розмові."""
        return call("info")

    @mcp.tool()
    def geo_locate(query: str, near: Optional[Ref] = None, limit: int = 5, crs: Optional[Literal["wgs84", "ucs2000", "sk42", "utm"]] = None) -> dict:
        """Знайти місце за текстом: координати в будь-якому записі (десяткові, градуси-мінути-секунди, UTM, MGRS, прямокутні Гаусса—Крюгера
        УСК-2000 / СК-42) або назва населеного пункту чи області. Використовуй першим, коли користувач називає місце словами чи числами.
        Повертає кандидатів із ref, назвою, областю (admin) і ознаку resolved. Якщо resolved=false — кандидатів кілька
        (однойменні села, невідома система координат): не вгадуй, запитай користувача і передавай далі ref обраного кандидата.
        near — місце, від якого рахувати відстань і напрям до кандидатів; crs — підказка системи координат, якщо користувач її назвав."""
        return call("locate", query=query, near=near, limit=limit, crs=crs)

    @mcp.tool()
    def geo_shape(kind: Literal["point", "line", "polygon", "circle", "sector"], points: Optional[list] = None, center: Optional[Ref] = None,
                  radius_m: Optional[float] = None, azimuth_from: Optional[float] = None, azimuth_to: Optional[float] = None,
                  name: Optional[str] = None, azimuth_kind: Literal["true", "grid", "magnetic"] = "true", azimuth_unit: Literal["deg", "mil6000"] = "deg",
                  declination_deg: Optional[float] = None) -> dict:
        """Створити геометричний об'єкт на сцені й отримати його id (pt1, ln2, pg3...) та розміри.
        circle / sector: center + radius_m у метрах (sector ще azimuth_from → azimuth_to за годинниковою стрілкою).
        Азимути: azimuth_kind true — істинний, grid — дирекційний кут (з поправкою на зближення меридіанів), magnetic — магнітний
        (потрібне схилення declination_deg, східне додатне); azimuth_unit deg — градуси, mil6000 — тисячні (поділки кутоміра, 6000 у колі).
        point / line / polygon: points — список місць (1 / ≥2 / ≥3).
        Місце (center, елемент points) — це назва («Новоселівка»), id наявного об'єкта, ref кандидата з geo_locate або [lon, lat].
        Передавай назви та id, а не координати: ядро знайде їх саме. Якщо назва неоднозначна, повернеться error зі списком candidates —
        запитай користувача. Далі в інших інструментах посилайся на об'єкт за його id."""
        return call("shape", kind=kind, points=points, center=center, radius_m=radius_m, azimuth_from=azimuth_from, azimuth_to=azimuth_to, name=name,
                    azimuth_kind=azimuth_kind, azimuth_unit=azimuth_unit, declination_deg=declination_deg)

    @mcp.tool()
    def geo_derive(op: Literal["buffer", "offset", "centroid", "hull", "envelope"], of: str, distance_m: Optional[float] = None,
                   bearing_deg: Optional[float] = None, name: Optional[str] = None, azimuth_kind: Literal["true", "grid", "magnetic"] = "true", azimuth_unit: Literal["deg", "mil6000"] = "deg",
                   declination_deg: Optional[float] = None) -> dict:
        """Побудувати новий об'єкт з наявного (of — його id): buffer — смуга/зона на distance_m метрів навколо;
        offset — точка, зміщена на distance_m метрів за азимутом bearing_deg (тип і одиниці — azimuth_kind / azimuth_unit, як у
        geo_shape; за замовчуванням істинний у градусах); centroid — центр; hull — опукла оболонка;
        envelope — охопний прямокутник. Повертає id і розміри нового об'єкта. Усі відстані в метрах."""
        return call("derive", op=op, of=of, distance_m=distance_m, bearing_deg=bearing_deg, name=name, azimuth_kind=azimuth_kind,
                    azimuth_unit=azimuth_unit, declination_deg=declination_deg)

    @mcp.tool()
    def geo_combine(op: Literal["intersection", "union", "difference"], a: str, b: str, name: Optional[str] = None) -> dict:
        """Перетин, об'єднання або різниця (a без b) двох об'єктів за їхніми id. Повертає id і розміри результату
        або {"empty": true}, якщо спільної частини немає."""
        return call("combine", op=op, a=a, b=b, name=name)

    @mcp.tool()
    def geo_relate(a: str, b: str, tolerance_m: float = 1.0) -> dict:
        """Як два об'єкти розташовані один відносно одного (a щодо b, за id): перетинає, торкається, всередині, містить, окремо;
        відстань у метрах, напрям від a до b, площа чи довжина спільної частини та її частка. Використовуй для питань
        «чи перетинає маршрут зону», «яка частина зони видимості в межах кола», «як далеко і в який бік»."""
        return call("relate", a=a, b=b, tolerance_m=tolerance_m)

    @mcp.tool()
    def geo_find(source: str, within: Optional[str] = None, near: Optional[Ref] = None, radius_m: Optional[float] = None,
                 nearest: Optional[int] = None, where: Optional[list[dict]] = None, time_from: Optional[str] = None,
                 time_to: Optional[str] = None, limit: int = 20, tz: str = "UTC") -> dict:
        """Що є в зоні або поруч. source — шар карти (roads, water, places; у районі ще rail, power, landuse, buildings — див. geo_info)
        або назва завантаженого набору даних. within — id об'єкта-зони; near — місце (id, назва, ref або [lon, lat]) разом із radius_m
        (метри) або nearest (k найближчих); без within і near шар шукається по всьому району, але лише за назвою
        (where з column=name, op eq або contains: «де річка Сіверський Донець»). Для шарів повертає об'єкти: ref («roads:308272» — стабільний, приймає будь-який інструмент
        як of/a/b/within/near), назва, клас, attrs (теги OSM: bridge, ford, surface, intermittent, voltage...), відстань у метрах, напрям,
        довжина всередині зони (inside_m, разом inside_km). Для набору даних — лише кількість рядків (розподіли дає geo_aggregate).
        where — список умов [{"column": "...", "op": "eq|ne|in|gt|ge|lt|le|between|contains", "value": ...}]; для шарів — будь-який
        атрибут (name, class, bridge, surface... див. geo_info), op eq|ne|in|contains; class приймає й українські слова
        (забудова, ліс, поле, річка, струмок, ЛЕП, міст, брід). Мости: [{"column": "bridge", "op": "eq", "value": "yes"}];
        забудова: [{"column": "class", "op": "eq", "value": "забудова"}]. time_from / time_to — межі часу ISO для наборів із часом,
        обидві включно (лише дата в time_to — уся ця доба); час без зсуву читається в поясі tz (назва IANA, напр. Europe/Kyiv;
        типово UTC, у ньому ж зберігається час), зі зсувом (Z, +02:00) — за зсувом. Так само ці три параметри працюють у всіх geo_*.
        Неоднозначна назва місця повертає error зі списком candidates — запитай користувача."""
        return call("find", source=source, within=within, near=near, radius_m=radius_m, nearest=nearest, where=where,
                    time_from=time_from, time_to=time_to, limit=limit, tz=tz)

    @mcp.tool()
    def geo_aggregate(source: str, by: list[Union[str, dict]], measure: Optional[str] = None,
                      agg: Literal["count", "sum", "avg", "min", "max"] = "count",
                      within: Optional[str] = None, where: Optional[list[dict]] = None, time_from: Optional[str] = None,
                      time_to: Optional[str] = None, limit: int = 50, tz: str = "UTC", path: Optional[str] = None,
                      background_step_m: Optional[float] = None) -> dict:
        """Згрупувати набір даних і порахувати: by — колонки та/або часові кошики "time:hour|day|week|month",
        циклічні "time:dow" (день тижня, 1 = понеділок) і "time:hourofday" (година 0…23); кошики рахуються в поясі tz
        (назва IANA, напр. Europe/Kyiv; типово UTC, у ньому ж зберігається час);
        і/або просторові ключі-об'єкти: {"key": "along", "of": "ln5", "step_m": 500, "max_offset_m": 200} — ділянка траси
        (лише точки в коридорі max_offset_m); {"key": "dist", "of": "<id, ref або шар roads|water…>", "bins_m": [50, 200, 1000]} —
        відстань; {"key": "zone", "of": ["pg1", "pg2"]} — у яку із зон потрапив рядок; {"key": "terrain", "of": "slope|elev|aspect|cover",
        "bins": [5, 15]} — місцевість у точці. Приклад: by=[{"key": "along", "of": "ln5", "step_m": 500, "max_offset_m": 200}, "time:day"].
        agg — count або sum/avg/min/max за колонкою measure. within — id об'єкта-зони (рахувати лише точки всередині).
        where — список умов [{"column": "...", "op": "eq|ne|in|gt|ge|lt|le|between|contains", "value": ...}]; time_from / time_to — як у
        geo_find (включно, у поясі tz). Мітки кошиків time:* — місцевий час поясу tz; min / max за часовою колонкою — UTC.
        source="background" — тло замість набору: рівномірні точки зони within з кроком background_step_m (типово 50 м) з тими самими
        ключами — очікуваний розподіл за площею (частка подій у класі проти частки площі класу).
        Повертає таблицю груп (columns, rows), загальну кількість відібраних рядків, keys (довжина траси, ділянки, площі зон).
        Якщо груп більше за limit — summary: підсумки за кожним ключем окремо (для along — ще length_m і per_km);
        path — уся таблиця у файл .parquet / .csv у теці даних. Назви колонок і їхні ролі дивись у geo_describe(<набір>)."""
        return call("aggregate", source=source, by=by, measure=measure, agg=agg, within=within, where=where,
                    time_from=time_from, time_to=time_to, limit=limit, tz=tz, path=path, background_step_m=background_step_m)

    @mcp.tool()
    def geo_compare(source: str, groups: list[dict], by: Optional[list[Union[str, dict]]] = None, within: Optional[str] = None,
                    where: Optional[list[dict]] = None, time_from: Optional[str] = None, time_to: Optional[str] = None,
                    exposure: Literal["auto", "area", "days", "none"] = "auto", reference: Optional[str] = None,
                    id: Optional[str] = None, tz: str = "UTC", show: bool = False) -> dict:
        """Порівняти 2…6 вибірок набору даних за тими самими ключами: частки, інтенсивності й відношення до опорної
        (reference, типово перша) з p і q (поправка на множинні порівняння). Для: періодів («до» / «після»), трас чи зон
        між собою, траси проти свого околу (кільце: geo_derive buffer → geo_combine difference), подій проти тла.
        groups — [{"name", "within"?, "where"?, "time_from"?, "time_to"?, "background_step_m"?}]: вибірка бере верхні
        within / where / time_from / time_to і перекриває їх своїми; background_step_m — тло: рівномірні точки її зони з цим кроком, м
        (очікуване за площею). by — ключі як у geo_aggregate (колонки, time:*, об'єкти {"key": "along"|"dist"|"zone"|"terrain", ...});
        без by — загальна кількість. exposure: days — на добу з даними (пропуски в наборі не рахуються нулями), area — на км² зони,
        none — лише частки; auto: різні періоди → days, різні зони → area, з тлом → none. id — колонка ідентифікатора об'єкта:
        нові, не зафіксовані (не «зниклі»), сталі об'єкти; застосовується лише явно (кандидати — у geo_describe).
        У відповіді — покриття кожної вибірки (рядків, діб із даними в поясі tz, time_range — в UTC), basis із поясненням,
        найбільші розриви.
        show=True — зміну на карту: кожна ділянка траси чи зона зафарбована за відношенням другої вибірки до опорної (зростання /
        спад; значущі — q < 0,05; ділянки без рядків теж видно), у відповіді view. Потребує рівно 2 вибірки й by з одного ключа
        along або zone.
        Приклад: groups=[{"name": "до", "time_to": "2026-03-31"}, {"name": "після", "time_from": "2026-04-01"}],
        by=[{"key": "along", "of": "ln5", "step_m": 500, "max_offset_m": 200}]."""
        return call("compare", source=source, groups=groups, by=by, within=within, where=where, time_from=time_from,
                    time_to=time_to, exposure=exposure, reference=reference, id=id, tz=tz, show=show)

    @mcp.tool()
    def geo_outliers(source: str, rows: Union[str, dict], cols: Union[str, dict], within: Optional[str] = None,
                     where: Optional[list[dict]] = None, time_from: Optional[str] = None, time_to: Optional[str] = None,
                     tz: str = "UTC", min_expected: float = 5.0, alpha: float = 0.05, top: int = 20, trend: bool = False,
                     show: bool = False) -> dict:
        """Знайти клітини таблиці «rows × cols» (по одному ключу, як у geo_aggregate), що відхиляються від очікуваного за
        підсумками свого рядка й стовпця: тижневий ритм і завжди жвава ділянка аномаліями не стають. Перевіряються клітини
        з очікуваним ≥ min_expected; поправка на множинні порівняння (FDR, q < alpha). У відповіді — top клітин зі спостереженим,
        очікуваним, відношенням і z, розмір таблиці (мітки часових кошиків — місцевий час поясу tz, він у basis.tz); повну таблицю
        дає geo_aggregate з path. trend=True з часовим cols
        (time:hour|day|week|month) — ще й монотонний тренд кожного рядка (Манн–Кендалл).
        show=True — відхилення на карту: ділянка траси чи зона кожної знайденої клітини з її кошиком часу (усі знайдені, а не лише
        top; до 1000 найсильніших) і позначки на шкалі часу, у відповіді view (null — нічого не знайдено). Потребує rows —
        ключ along або zone, cols — time:hour|day|week|month.
        Приклад: rows={"key": "along", "of": "ln5", "step_m": 500, "max_offset_m": 200}, cols="time:day"."""
        return call("outliers", source=source, rows=rows, cols=cols, within=within, where=where, time_from=time_from,
                    time_to=time_to, tz=tz, min_expected=min_expected, alpha=alpha, top=top, trend=trend, show=show)

    @mcp.tool()
    def geo_describe(target: str) -> dict:
        """Короткий опис словами та цифрами: id об'єкта (тип, розміри в м/км/км², центр, найближчий населений пункт, область,
        що перетинає), назва набору даних (кількість рядків, колонки з ролями, часовий діапазон — в UTC) або "scene" (що зараз є на сцені)."""
        return call("describe", target=target)

    @mcp.tool()
    def geo_show(targets: list[str], mode: Literal["auto", "points", "grid", "density"] = "auto", within: Optional[str] = None,
                 where: Optional[list[dict]] = None, time_from: Optional[str] = None, time_to: Optional[str] = None,
                 cell_m: Optional[float] = None, measure: Optional[str] = None, agg: Literal["count", "sum", "avg", "min", "max"] = "count",
                 columns: Optional[list[str]] = None, title: Optional[str] = None, along: Optional[dict] = None,
                 tz: str = "UTC") -> dict:
        """Показати користувачеві на карті: targets — id об'єктів і/або назви наборів даних.
        Для набору даних: mode auto (точки, якщо їх до 5000, інакше щільність), points, grid (клітинки cell_m метрів зі значенням
        agg за measure) або density (теплова карта). within — id зони, where / time_from / time_to / tz — ті самі фільтри, що в
        geo_find (межі включно; час без зсуву читається в поясі tz, типово UTC). У відповіді кожне відображення має time — його
        вікно {from, to} у секундах епохи UTC, піввідкрите [from, to).
        columns — які колонки показати в підказці точки на карті (до моделі вони не повертаються).
        along — траса, розфарбована за ділянками (режим grid): ключ як у geo_aggregate, напр.
        {"key": "along", "of": "ln5", "step_m": 500, "max_offset_m": 200}; значення ділянки — рядків на км або agg за measure.
        Повертає, що показано, і url сторінки з картою, якщо його задано (GEO_MAP_URL) — тоді назви його користувачеві."""
        return call("show", targets=targets, mode=mode, within=within, where=where, time_from=time_from, time_to=time_to,
                    cell_m=cell_m, measure=measure, agg=agg, columns=columns, title=title, along=along, tz=tz)

    @mcp.tool()
    def geo_load(path: str, name: Optional[str] = None) -> dict:
        """Завантажити файл із точковими даними (.parquet або .csv із домашньої теки користувача) як набір даних.
        Повертає картку: назву набору, кількість рядків, охоплення, колонки з ролями (time / category / measure / text / id);
        час у картці (time_range, min / max колонок) — UTC: у ньому зберігаються дані.
        Далі звертайся до набору за назвою в geo_find, geo_aggregate, geo_show, geo_describe."""
        return call("load", path=path, name=name)

    @mcp.tool()
    def geo_terrain(target: Ref, aspects: Optional[list[Literal["cover", "relief", "water", "soil", "roads"]]] = None) -> dict:
        """Опис місцевості будь-де в межах району з geo_info: target — id зони, лінії чи точки, ref, назва місця або [lon, lat].
        aspects (за замовчуванням усі, для яких є шари): cover — склад покриву (ліс, рілля, забудова...), висота рослинності,
        втрати лісу; relief — висоти, схили за класами, експозиція, форми рельєфу (для лінії — стислий профіль); water — вода
        постійна й сезонна, річки, струмки, мости, броди (для лінії — перетини з водою); soil — механічний склад ґрунту
        (модельна оцінка 250 м, без вологості); roads — кількість і км доріг за класами, мости (для лінії чи точки — у смузі 100 м).
        Кожна частина має sources із назвою та роком шару — називай рік у відповіді. Немає шару → частина {"missing": текст}.
        Пораховане можна дістати: find — готові аргументи geo_find для мостів, бродів і кожної річки; перетини лінії мають ref «ln5@1200» — працює в будь-якому інструменті."""
        return call("terrain", target=target, aspects=aspects)

    @mcp.tool()
    def geo_select(within: str, cover: Optional[list[str]] = None, slope_min_pct: Optional[float] = None, slope_max_pct: Optional[float] = None,
                   canopy_min_m: Optional[float] = None, canopy_max_m: Optional[float] = None, road_dist_min_m: Optional[float] = None,
                   road_dist_max_m: Optional[float] = None, water_dist_min_m: Optional[float] = None, water_dist_max_m: Optional[float] = None,
                   landform: Optional[list[Literal["вершина", "гребінь", "схил", "рівнина", "балка", "долина"]]] = None,
                   elev_min_m: Optional[float] = None, elev_max_m: Optional[float] = None,
                   aspect: Optional[list[Literal["північ", "північний схід", "схід", "південний схід", "південь", "південний захід",
                                                 "захід", "північний захід"]]] = None,
                   min_area_m2: float = 10000, name: Optional[str] = None) -> dict:
        """Знайти в зоні within (id полігону) ділянки, що задовольняють усі умови разом, і покласти їх на сцену одним об'єктом.
        cover — класи покриву: ліс, чагарники, луки й трави, рілля, забудова, голий ґрунт, вода, болота й заболочені;
        slope_*_pct — схил у % (100 % = 45°); canopy_*_m — висота рослинності, м; road_dist_* / water_dist_* — відстань до дороги чи води, м;
        landform — форми рельєфу; elev_*_m — висота над рівнем моря, м; aspect — куди дивиться схил («північні схили» = ["північ"],
        сектор ±22,5°, рівні ділянки не мають експозиції). Не задана умова не діє. Дрібні частини < min_area_m2 відкидаються.
        Повертає id об'єкта, площу, кількість частин, частку зони, умови текстом і джерела з роками;
        largest — до 5 найбільших частин з ref «pg3/1» (1 — найбільша) і площею: ref працює в будь-якому інструменті."""
        return call("select", within=within, cover=cover, slope_min_pct=slope_min_pct, slope_max_pct=slope_max_pct,
                    canopy_min_m=canopy_min_m, canopy_max_m=canopy_max_m, road_dist_min_m=road_dist_min_m, road_dist_max_m=road_dist_max_m,
                    water_dist_min_m=water_dist_min_m, water_dist_max_m=water_dist_max_m, landform=landform, elev_min_m=elev_min_m,
                    elev_max_m=elev_max_m, aspect=aspect, min_area_m2=min_area_m2, name=name)

    @mcp.tool()
    def geo_features(within: str, kind: Literal["ridge", "valley", "peak", "steep", "flat", "drainage"], limit: int = 20,
                     name: Optional[str] = None) -> dict:
        """Форми рельєфу в зоні within (id полігону): ridge — гребені, valley — балки й долини, peak — вершини, steep — круті схили,
        flat — рівні ділянки, drainage — лінії стоку (тальвеги балок і пересохлих русел, з висот). Усі знайдені кладуться на сцену
        одним об'єктом; повертає його id, кількість і метрики п'яти найбільших, кожна з ref «pg3/2» — окрема частина, що працює в будь-якому інструменті."""
        return call("features", within=within, kind=kind, limit=limit, name=name)

    @mcp.tool()
    def geo_visibility(observer: Ref, range_m: float = 3000, observer_height_m: float = 1.7, target_height_m: float = 2.0,
                       vegetation: bool = True, name: Optional[str] = None) -> dict:
        """Що видно з точки observer (id точки, назва, ref або [lon, lat]) у радіусі range_m — і, симетрично, звідки видно її.
        Рахується на вимогу з висот (і висоти рослинності, якщо vegetation і шар є) будь-де в районі. Кладе на сцену зону видимості
        та точку спостереження; повертає їхні id, видиму площу, частку кола, частки за 8 напрямками, припущення і джерела."""
        return call("visibility", observer=observer, range_m=range_m, observer_height_m=observer_height_m,
                    target_height_m=target_height_m, vegetation=vegetation, name=name)

    @mcp.tool()
    def geo_sightline(a: Ref, b: Ref, observer_height_m: float = 1.7, target_height_m: float = 2.0, vegetation: bool = True) -> dict:
        """Пряма видимість між двома місцями: чи видно b з a, відстань, де і чим закрито (рельєф чи рослинність), запас над перешкодою."""
        return call("sightline", a=a, b=b, observer_height_m=observer_height_m, target_height_m=target_height_m, vegetation=vegetation)

    @mcp.tool()
    def geo_profile(target: str, n: int = 50) -> dict:
        """Профіль уздовж лінії (id об'єкта-лінії, напр. маршруту): довжина, висоти, набір і втрата висоти, найбільший і середній схил,
        км крутих ділянок, ключові точки та n семплів; якщо є шар води — де лінія перетинає воду і чи є там міст чи брід.
        Ключові точки й перетини мають ref «ln5@1200» (точка на лінії line за метрами від початку) — працює в будь-якому інструменті.
        overlays — інші об'єкти сцени (зони видимості, шматки маршрутів…), через які йде лінія, з проміжками [from_m, to_m]."""
        return call("profile", target=target, n=n)

    @mcp.tool()
    def geo_route(a: Ref, b: Ref, mode: Literal["drive", "walk"] = "drive", name: Optional[str] = None,
                  via: Optional[list[Ref]] = None, avoid: Optional[list[str]] = None) -> dict:
        """Маршрут дорогами від a до b (id точки, назва, ref або [lon, lat]): найкоротший шлях мережею доріг району (OSM).
        mode: drive — без стежок і пішохідних доріжок; walk — усіма дорогами й стежками. via — місця, через які пройти, по черзі;
        avoid — id зон (полігонів), якими не їхати: дороги через них не використовуються (точку чи лінію спершу обведіть
        geo_derive buffer). Кладе лінію маршруту на сцену й повертає
        її id, довжину, відстань навпростець (straight_m), скільки метрів від a і b до найближчої дороги (snap_m), довжину за
        класами доріг і кількість мостів. Профіль висот і перетини води вздовж маршруту — geo_profile(target=id).
        Рахується лише довжина: без швидкостей, одностороннього руху й заборон. Якщо дороги між точками в даних не з'єднані,
        повертає помилку — тоді так і скажи, а не видавай пряму лінію за маршрут."""
        return call("route", a=a, b=b, mode=mode, name=name, via=via, avoid=avoid)

    @mcp.tool()
    def geo_remove(targets: Optional[list[str]] = None, keep: Optional[list[str]] = None, all: bool = False,
                   include_user: bool = False) -> dict:
        """Прибрати об'єкти з карти. Рівно одне з: targets — id, які видалити (pg3, ln5, pt2, відображення v1);
        keep — видалити все, крім цих id; all=true — видалити все, створене асистентом.
        Об'єкти користувача (намальовані, додані ним) keep і all не чіпають; include_user=true — коли користувач сам прямо попросив
        прибрати й своє («прибери все, крім маршруту»): тоді keep / all видаляють і їх.
        Повертає {"removed": [...], "kept_user": [...], "not_found": [...]}.
        Проміжні об'єкти (буфери, шматки перетинів) прибирай сам, коли вони більше не потрібні; автоматично їх прибирає лише
        вбудований агент модуля після своєї відповіді."""
        return call("remove", targets=targets, keep=keep, all=all or None, include_user=include_user or None)

    @mcp.tool()
    def geo_ask(question: str) -> dict:
        """Віддати питання про місцевість цілком агентові геомодуля: він сам вибере й викличе інструменти geo_* і відповість
        словами. Повертає answer (текст українською), objects — id об'єктів, які він лишив на сцені (далі їх можна передавати
        в інші geo_* чи geo_export), і model. Розмова продовжується між викликами в межах MCP-сеансу. Повільніше й дорожче за
        прямі виклики інструментів (модель, 10–60 с); якщо на сервері немає ключа моделі — помилка з code=no_model."""
        if _api():
            return post("/api/geo/ask", {"question": question})
        from . import agent
        sid = _session()
        return agent.delegate(service().session(sid), question, session=sid)

    @mcp.tool()
    def geo_add(geojson: Optional[dict] = None, path: Optional[str] = None, name: Optional[str] = None) -> dict:
        """Покласти на сцену свою геометрію, щоб далі працювати з нею за id: GeoJSON-геометрія, Feature або FeatureCollection
        (кожен об'єкт окремо, до 500), координати WGS84 у порядку [lon, lat]; або path — файл .geojson у теці даних сервера.
        name — назва (для одного об'єкта); інакше береться properties.name. Повертає added: id, назву, тип, площу чи довжину."""
        return call("add", geojson=geojson, path=path, name=name)

    @mcp.tool()
    def geo_export(targets: Optional[list[str]] = None, path: Optional[str] = None, simplify_m: Optional[float] = None,
                   source: Optional[str] = None, within: Optional[str] = None, where: Optional[list[dict]] = None,
                   time_from: Optional[str] = None, time_to: Optional[str] = None, by: Optional[list[dict]] = None,
                   columns: Optional[list[str]] = None, tz: str = "UTC") -> dict:
        """Віддати об'єкти як GeoJSON FeatureCollection — щоб передати їх іншому агентові чи програмі. targets — id об'єктів
        або інші посилання (pg3/2, roads:308272). Без path — у відповідь, до 5000 вершин (більше — задайте simplify_m, спрощення
        в метрах); з path — файл .geojson у теці даних сервера (GEO_LOAD_DIR). Координати йдуть у відповідь лише тут:
        для відповіді користувачеві вони не потрібні.
        Або замість targets — source: рядки набору даних повністю у файл path (.parquet або .csv, обов'язковий) з фільтрами
        within / where / time_from / time_to / tz як у geo_find; by — ключі-об'єкти як у geo_aggregate, що стають колонками
        (ділянка траси, відстань, зона, місцевість); columns — які колонки набору (типово всі, з lon і lat). Час у файлі — UTC.
        Повертає path, rows і columns."""
        return call("export", targets=targets, path=path, simplify_m=simplify_m, source=source, within=within, where=where,
                    time_from=time_from, time_to=time_to, by=by, columns=columns, tz=tz)

    @mcp.tool()
    def geo_tracks(source: str, op: Literal["summary", "visits", "stops", "speeds", "paths"] = "summary", id: Optional[str] = None,
                   within: Optional[str] = None, where: Optional[list[dict]] = None, time_from: Optional[str] = None,
                   time_to: Optional[str] = None, max_gap_s: Optional[float] = None, radius_m: float = 50.0,
                   min_duration_s: float = 300, limit: int = 50, show: bool = False, tz: str = "UTC") -> dict:
        """Треки: набір даних, де ті самі об'єкти мають багато положень у часі. id — колонка ідентифікатора об'єкта з картки
        набору (geo_describe → object_id_candidates); не вгадуй — без id прийде помилка з кандидатами, спитай користувача.
        op: summary — чи це справді треки, медіанний проміжок між відліками (з нього обирай max_gap_s); visits — коли кожен
        об'єкт увійшов у зону within і вийшов (час перетину межі інтерполюється, проміжок > max_gap_s — неточний перетин);
        stops — зупинки (у межах radius_m не менше min_duration_s с); speeds — відстань і швидкість на об'єкт;
        paths — проходи: суцільний рух об'єкта без пропусків понад max_gap_s, на об'єкт — відліків, шлях у метрах, тривалість,
        перший і останній відлік (найдовші за шляхом першими).
        Для stops/speeds/paths/summary within лише відбирає рядки. where / time_from / time_to / tz — як у geo_find. Повертає до
        limit записів, total, truncated і basis (id, час, рядків, примітки). Час у відповіді (enter, exit, start, end, time_range) —
        завжди UTC, хоч би в якому поясі задано межі: називаючи його користувачеві, переведи в його пояс або скажи «UTC».
        show=true — ще й покласти результат на карту (лише paths, stops, visits; у відповіді view — відображення, як у geo_show):
        paths — лінії руху з часом кожної вершини, окрема на кожен прохід: до 200 об'єктів із найбільшою кількістю відліків
        (objects із objects_total), довгі лінії проріджуються (decimated — кожна котра вершина лишилась); stops — точки зупинок
        із початком, кінцем і тривалістю (до 5000 найдовших: n із total); visits — по дві точки на візит: де й коли об'єкт
        увійшов у зону і де вийшов (до 5000 найдовших візитів). Коли малювати нічого, view = null і пояснення в basis.notes.
        Приклади: geo_tracks(source="pts", op="visits", id="object_id", within="pg1", max_gap_s=600);
        «покажи, як рухались» → geo_tracks(source="pts", op="paths", id="object_id", show=true)."""
        return call("tracks", source=source, op=op, id=id, within=within, where=where, time_from=time_from, time_to=time_to,
                    max_gap_s=max_gap_s, radius_m=radius_m, min_duration_s=min_duration_s, limit=limit, show=show or None, tz=tz)

    @mcp.tool()
    def geo_collect(refs: Optional[list[Ref]] = None, source: Optional[str] = None, within: Optional[str] = None,
                    near: Optional[Ref] = None, radius_m: Optional[float] = None, where: Optional[list[dict]] = None,
                    limit: int = 5000, name: Optional[str] = None, as_points: bool = False) -> dict:
        """Зібрати будь-який список в ОДИН об'єкт сцени (мультиточка / мультилінія / мультиполігон), щоб далі діяли буфер, перетин,
        маршрут, агрегати. Рівно одне з:
        refs — список посилань: id об'єкта сцени (pg3, ln5, pt2), частина мультиоб'єкта «pg3/2» (1 — найбільша),
        точка на лінії «ln5@1200» (метри від початку), об'єкт шару «roads:308272» (ref із geo_find), кандидат «place:137», [lon, lat];
        source — шар (roads, water, rail, power, landuse, buildings, places) чи набір даних, разом із within (id зони) або near + radius_m
        і where як у geo_find (для шарів — будь-які атрибути OSM: class, name, bridge, surface, ...; op eq|ne|in|contains).
        Лінії й точки OSM беруться як є, без буфера. Змішати точки, лінії й полігони в одному об'єкті не можна — зберіть їх окремо,
        або as_points=true: по точці на кожен (середина лінії, внутрішня точка полігону) — «познач точкою кожен міст».
        Покрив (ліс, забудова, вода) повніший у geo_select(cover=…); landuse / buildings з OSM — лише нанесене.
        Повертає id нового об'єкта, count (скільки зібрано), total, truncated і parts — кожна частина далі адресується як «<id>/k».
        Порожній вибір → {"empty": true, "count": 0}, об'єкт не створюється.
        Приклад: мости в зоні pg1 → geo_collect(source="roads", within="pg1", where=[{"column": "bridge", "op": "eq", "value": "yes"}])."""
        return call("collect", refs=refs, source=source, within=within, near=near, radius_m=radius_m, where=where, limit=limit, name=name,
                    as_points=as_points or None)

    @mcp.tool()
    def geo_pick(of: str, rank: Literal["largest", "smallest", "longest", "highest", "lowest", "nearest"] = "largest", n: int = 1,
                 near: Optional[Ref] = None, name: Optional[str] = None) -> dict:
        """Обрати n частин мультиоб'єкта of (результат geo_select, geo_features, geo_collect …) і покласти їх окремим об'єктом.
        rank: largest / smallest — за площею (полігони) чи довжиною (лінії); longest — за довжиною; highest / lowest — за висотою
        рельєфу (для полігонів і ліній — найвища / найнижча точка всередині, для точок — висота в точці; потрібен район);
        nearest — найближчі до near (місце, id або [lon, lat]), відстань у метрах.
        Повертає id нового об'єкта і picked — для кожної обраної частини її посилання «<of>/k» (те саме, що приймають інші інструменти)
        та метрику (area_m2, length_m, elevation_m або distance_m).
        Приклад: найбільша ділянка з pg4 → geo_pick(of="pg4", rank="largest") → picked=[{"ref": "pg4/1", "area_m2": ...}]."""
        return call("pick", of=of, rank=rank, n=n, near=near, name=name)


def build(name: str = "geo", instructions: str = INSTRUCTIONS) -> MCPServer:
    mcp = MCPServer(name, instructions=instructions, middleware=[_bind_session])
    register(mcp)
    return mcp


def main(argv=None, mcp: MCPServer | None = None) -> None:
    ap = argparse.ArgumentParser(prog="geo-mcp", description="MCP-сервер геомодуля (stdio за замовчуванням)")
    ap.add_argument("--http", type=int, metavar="PORT", help="streamable HTTP на цьому порту (шлях /mcp)")
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)
    mcp = mcp or build()
    if not a.http:
        mcp.run()
        return
    access.check_exposed(a.host)
    import uvicorn
    uvicorn.run(guarded(mcp.streamable_http_app(host=a.host)), host=a.host, port=a.http)


def guarded(app):
    """ASGI-обгортка: HTTP-запит без токена (якщо GEO_TOKEN задано) отримує 401 ще до MCP."""
    async def run(scope, receive, send):
        if scope["type"] == "http":
            auth = dict(scope.get("headers") or []).get(b"authorization", b"").decode("latin-1")
            if not access.allowed(auth):
                await send({"type": "http.response.start", "status": 401, "headers": [(b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": b""})
                return
        await app(scope, receive, send)
    return run


if __name__ == "__main__":
    main()
