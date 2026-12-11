"""HTTP-обгортка геоядра: /api/geo/* (MCP-інструменти та браузерний UI ходять сюди; стан живе в процесі сервера).

?session=<id> на маршрутах сцени — окрема сцена сеансу (GeoService.session); без нього — спільна.
GEO_TOKEN задано → без токена в Authorization відповідь 401 (geo.access)."""
from __future__ import annotations
import threading
from typing import Optional
from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query
from fastapi.responses import Response
from . import access
from .layers import region as R
from .service import GeoService, NotFound, TOOLS


def _auth(authorization: str = Header("")):
    if not access.allowed(authorization):
        raise HTTPException(401, "потрібен токен геомодуля", headers={"WWW-Authenticate": 'Basic realm="geo", charset="UTF-8"'})


router = APIRouter(prefix="/api/geo", dependencies=[Depends(_auth)])
_SVC: Optional[GeoService] = None
_SVC_LOCK = threading.Lock()


def service() -> GeoService:
    global _SVC
    with _SVC_LOCK:
        if _SVC is None:
            _SVC = GeoService()     # теки даних — з OSM_DIR / GAZ_DIR
        return _SVC


def _svc(session: str = "") -> GeoService:
    try:
        return service().session(session)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/call/{tool}")
def call(tool: str, params: Optional[dict] = Body(None), src: str = "mcp", session: str = ""):
    if tool not in TOOLS:
        raise HTTPException(404, f"невідомий інструмент {tool}; доступні: {', '.join(TOOLS)}")
    return _svc(session).call(tool, params, src)


@router.post("/ask")
def ask(body: dict = Body(...), session: str = ""):
    """Питання словами вбудованому агентові: {"question", "selected"?} → answer, objects (id на сцені сеансу), model.
    Модель і ключ — сервера; споживач, що рахує ліміти чи ключі сам, має закрити цей маршрут у себе."""
    q = body.get("question")
    if not isinstance(q, str) or not q.strip() or len(q) > 4000:
        raise HTTPException(400, "потрібне поле question: текст до 4000 знаків")
    sel = body.get("selected")
    if sel is not None and not (isinstance(sel, list) and all(isinstance(x, str) for x in sel)):
        raise HTTPException(400, "selected — список id об'єктів")
    from . import agent
    svc = _svc(session)
    return agent.delegate(svc, q.strip(), session=session, selected=sel)


@router.get("/info")
def info(session: str = ""):
    out = _svc(session)._call("info")      # без запису в журнал кроків: UI питає це часто
    reg = R.current()
    if out.get("region") and reg and reg.tiles:
        out["region"]["tiles"] = sorted(reg.tiles)   # UI малює рамку по тайлах; моделі вистачає кількості
    return out


def _region() -> R.Region:
    r = R.current()
    if r is None:
        raise HTTPException(404, f"район не підключено: задайте {R.ENV_DIR}")
    return r


@router.get("/raster/{layer}.png")
def raster(layer: str, bbox: str, w: int = 512, h: int = 512):
    from .layers import render
    try:
        b = [float(v) for v in bbox.split(",")]
        assert len(b) == 4 and b[0] < b[2] and b[1] < b[3] and w > 0 and h > 0
    except (ValueError, AssertionError):
        raise HTTPException(400, "bbox=lon_min,lat_min,lon_max,lat_max (min < max), w і h > 0")
    try:
        png = render.png(_region(), layer, b, min(w, 2048), min(h, 2048))
    except R.LayerMissing as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


def _bbox(bbox: str) -> list:
    try:
        b = [float(v) for v in bbox.split(",")]
        assert len(b) == 4 and b[0] < b[2] and b[1] < b[3]
        return b
    except (ValueError, AssertionError):
        raise HTTPException(400, "bbox=lon_min,lat_min,lon_max,lat_max (min < max)")


def _tile(fn):
    try:
        png = fn()
    except R.LayerMissing as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@router.get("/terrain/{z}/{x}/{y}.png")
def terrain_tile(z: int, x: int, y: int):
    """Висоти dem у кодуванні terrarium — джерело raster-dem для 3D рельєфу й відмивки."""
    from .layers import render
    return _tile(lambda: render.terrarium_tile(_region(), z, x, y))


@router.get("/basemap/{z}/{x}/{y}.png")
def basemap_tile(z: int, x: int, y: int):
    """Підкладка карти: покрив району приглушеною палітрою, тайлами 256 px."""
    from .layers import render
    return _tile(lambda: render.base_tile(_region(), z, x, y))


VECTOR_MAX = 12000
MAJOR_ROADS = ("motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link", "primary_link", "secondary_link",
               "tertiary_link")
ROAD_TIERS = ((0, MAJOR_ROADS), (9, ("unclassified", "track")), (11, ("residential", "living_street", "service", "road")),
              (13, ("footway", "path", "cycleway", "bridleway", "steps", "pedestrian")))


@router.get("/vector/{layer}.geojson")
def vector_bbox(layer: str, bbox: str, z: float = 12):
    """Векторний шар району в рамці: не більше VECTOR_MAX об'єктів, спрощення ≈ пів пікселя на зумі z; дрібні дороги — від z 11."""
    import shapely
    from shapely.geometry import mapping
    from .layers import vector
    b = _bbox(bbox)
    try:
        if layer == "roads":
            # why: без порядку ліміт різав навмання (навіть tertiary); класи йдуть за важливістю, ґрунтові (track) — уже з z 9
            rows = []
            for zmin, classes in ROAD_TIERS:
                if z >= zmin and len(rows) <= VECTOR_MAX:
                    rows += vector.query(_region(), layer, bbox=b, where_sql=f"class in ({','.join('?' * len(classes))})",
                                         params=list(classes), limit=VECTOR_MAX + 1 - len(rows))
        else:
            rows = vector.query(_region(), layer, bbox=b, limit=VECTOR_MAX + 1)
    except R.LayerMissing as e:
        raise HTTPException(404, str(e))
    tol = 360 / 2 ** max(0.0, min(z, 22)) / 512
    feats = []
    for g, props in rows[:VECTOR_MAX]:
        g = shapely.simplify(g, tol)
        if not g.is_empty:
            feats.append({"type": "Feature", "properties": {k: props.get(k) for k in ("class", "name", "surface", "tracktype", "bridge") if props.get(k)}, "geometry": mapping(g)})
    return {"type": "FeatureCollection", "features": feats, "truncated": len(rows) > VECTOR_MAX}


@router.get("/places.geojson")
def places(bbox: str, limit: int = 30):
    """Населені пункти газетира в рамці, найбільші першими (rank), не більше limit ≤ 100 — для підписів на карті."""
    b = _bbox(bbox)
    ps = sorted((p for p in service().gaz.places if p["kind"] != "oblast" and b[0] <= p["lon"] <= b[2] and b[1] <= p["lat"] <= b[3]),
                key=lambda p: p["rank"])
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": p["name"], "kind": p["kind"], "rank": p["rank"]},
         "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]}} for p in ps[:max(0, min(limit, 100))]]}


@router.get("/legend/{layer}")
def legend(layer: str):
    from .layers import render
    try:
        return render.legend(_region(), layer)
    except R.LayerMissing as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/steps")
def steps(after: int = 0, session: str = ""):
    return {"steps": _svc(session).steps_after(after)}


@router.get("/scene")
def scene(session: str = ""):
    return _svc(session).scene()


@router.get("/timeline")
def timeline(view: list[str] = Query([]), source: list[str] = Query([]), tz: str = "UTC", bins: str = "240", session: str = ""):
    """Шкала часу сцени для панелі часу: рядки відображень (view) і наборів (source) по спільних кошиках часу в поясі tz;
    без view і source — усе на сцені, що має час. У журнал кроків не пишеться."""
    try:
        return _svc(session).timeline(view, source, tz, bins)
    except NotFound as e:
        raise HTTPException(404, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.get("/objects.geojson")
def objects_geojson(session: str = ""):
    return _svc(session).objects_geojson()


@router.get("/basemap.geojson")
def basemap():
    return service().gaz.adm1_geojson()


@router.get("/view/{vid}.{ext}")
def view(vid: str, ext: str, session: str = "", t0: Optional[str] = None, t1: Optional[str] = None, vmax: Optional[str] = None):
    """Тіло відображення. t0, t1 — вікно часу [t0, t1) у секундах епохи UTC (можна одну межу): points / grid / density
    рахуються для нього замість власного вікна (GeoJSON з верхніми полями n і max, для grid — ще й cell_m; PNG у тій самій
    рамці із заголовками X-Geo-N, X-Geo-Max), решта режимів і відображення набору, завантаженого заново, віддають збережене тіло. vmax — верх шкали density. Відображення не змінюється,
    у журнал кроків нічого не йде."""
    svc = _svc(session)
    try:
        win = [None if x in (None, "") else float(x) for x in (t0, t1, vmax)]
    except ValueError:
        raise HTTPException(400, "t0, t1 — секунди епохи UTC, vmax — додатне число")
    try:
        v = svc.view(vid)
        if ext != ("png" if v["media"] == "image/png" else "geojson"):
            raise HTTPException(404, f"відображення {vid} має адресу {v['meta']['url']}")
        body, media, headers = svc.render_view(vid, *win)
    except KeyError:
        raise HTTPException(404, f"відображення {vid} не знайдено")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(body, media_type=media, headers={"Cache-Control": "no-store", **headers})


@router.post("/objects")
def add_object(body: dict = Body(...), session: str = ""):
    if not isinstance(body.get("geometry"), dict):
        raise HTTPException(400, "потрібне поле geometry (GeoJSON geometry)")
    svc = _svc(session)
    try:
        return svc.add_object(body["geometry"], **{k: body.get(k) for k in ("name", "kind", "origin", "id")})
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"не вдалося прочитати geometry: {e}")


@router.post("/geometry")
def geometry(body: dict = Body(...), session: str = ""):
    """Геометрія місця для маршрутизатора (via / avoid / attract): {"ref": id | ref | назва | [lon, lat]}."""
    from .mcp_server import resolve_geometry
    return resolve_geometry(_svc(session), body.get("ref"))


@router.delete("/objects/{id}")
def delete_object(id: str, session: str = ""):
    svc = _svc(session)
    try:
        svc.delete_object(id)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0]) if e.args else id)
    return {"deleted": id}


@router.delete("/views/{id}")
def delete_view(id: str, session: str = ""):
    svc = _svc(session)
    try:
        svc.delete_view(id)
    except KeyError:
        raise HTTPException(404, f"відображення {id} не знайдено")
    return {"deleted": id}


@router.post("/clear")
def clear(session: str = ""):
    svc = _svc(session)
    svc.clear()
    return {"cleared": True, "version": svc.version}
