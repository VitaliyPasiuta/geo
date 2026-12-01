"""Вода: сезонність (water_seasonality), лінії стоку з висот, перетини з річками, мости й броди (OSM)."""
from __future__ import annotations
import heapq
from collections import defaultdict
import numpy as np
import shapely
from scipy import ndimage
from .. import ops
from . import raster, vector
from .raster import M_PER_DEG_LAT, m_per_deg_lon
from .region import LayerMissing, Region

STREAM_CLASSES = {"stream", "ditch", "drain"}
WHAT = {"river": "річка", "canal": "канал", "stream": "струмок", "ditch": "струмок", "drain": "струмок"}
NEAR_M = 30.0                      # міст/брід рахуємо, якщо дорога з тегом за ≤ 30 м від точки перетину
TAGGED_SQL = "tags like '%\"bridge\"%' or tags like '%\"ford\"%'"


def _yes(props, key):
    return str(props.get(key) or "no").lower() not in ("no", "0", "false")


def describe(region: Region, geom) -> dict:
    """Polygon → {"water_km2","permanent_km2","seasonal_km2" (1–11 місяців),"rivers": [{"name","class","length_km"}] (до 10),
        "streams_km","bridges","fords","sources"}. Відсутній шар → відповідна частина {"missing": текст}, а не виняток."""
    rp = geom.representative_point()
    region.check(rp.x, rp.y)
    out, sources = {}, []
    try:
        win = raster.read_geom(region, "water_seasonality", geom)
        m = win.mask(geom)
        v = win.data[m]
        km2 = win.cell_area_m2 / 1e6
        out.update(water_km2=round(float((v >= 1).sum() * km2), 3), permanent_km2=round(float((v == 12).sum() * km2), 3),
                   seasonal_km2=round(float(((v >= 1) & (v < 12)).sum() * km2), 3))
        sources.append(region.source("water_seasonality"))
    except LayerMissing as e:
        out["water_km2"] = {"missing": str(e)}
    fords = 0
    try:
        lengths, streams = defaultdict(float), 0.0
        for g, p in vector.query(region, "water", geom=geom):
            fords += _yes(p, "ford")
            if "Line" not in g.geom_type:
                continue
            km = ops.length_m(g.intersection(geom)) / 1000
            if p["class"] in STREAM_CLASSES:
                streams += km
            else:
                lengths[(p["name"], p["class"])] += km
        out["rivers"] = [{"name": n, "class": c, "length_km": round(km, 2)}
                         for (n, c), km in sorted(lengths.items(), key=lambda t: -t[1])[:10]]
        out["streams_km"] = round(streams, 2)
        sources.append(region.source("water"))
    except LayerMissing as e:
        out["rivers"] = {"missing": str(e)}
    try:
        tagged = [p for _, p in vector.query(region, "roads", geom=geom, where_sql=TAGGED_SQL)]
        out["bridges"] = sum(_yes(p, "bridge") for p in tagged)
        out["fords"] = fords + sum(_yes(p, "ford") for p in tagged)
        sources.append(region.source("roads"))
    except LayerMissing as e:
        out["bridges"] = out["fords"] = {"missing": str(e)}
    out["sources"] = sources
    return out


def _flow_tree(z):
    """Priority-flood (Barnes 2014): ями й рівні ділянки заповнюються на льоту, кожна клітина отримує приймача —
    найнижчого сусіда з уже оброблених (D8 за заповненими висотами). → (receiver flat-index або -1, порядок обробки)."""
    rows, cols = z.shape
    W = cols + 2
    valid = np.pad(np.isfinite(z), 1)
    zz = np.pad(np.where(np.isfinite(z), z, 0.0), 1).ravel().tolist()
    seeds = np.flatnonzero((valid & ~ndimage.binary_erosion(valid, np.ones((3, 3)))).ravel())
    vis = (~valid).ravel().tolist()
    rec = [-1] * len(zz)
    heap, n = [], 0
    for i in seeds.tolist():
        vis[i] = True
        heap.append((zz[i], n, i)); n += 1
    heapq.heapify(heap)
    offs = (-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1)
    order = []
    push, pop = heapq.heappush, heapq.heappop
    while heap:
        e, _, i = pop(heap)
        order.append(i)
        for o in offs:
            j = i + o
            if not vis[j]:
                vis[j] = True
                rec[j] = i
                n += 1                              # FIFO на рівних висотах: стік рівниною йде паралельно, а не віялом
                push(heap, (zz[j] if zz[j] > e else e, n, j))
    return rec, order, W


def drainage(region: Region, zone, min_catchment_km2: float = 1.0, limit: int = 50) -> list[dict]:
    """Лінії стоку з DEM (D8, накопичення стоку) — тальвеги балок і пересохлих русел.
    [{"geometry": shapely LineString/MultiLineString, "name": "лінія стоку", "props": {"catchment_km2","length_km"}}]."""
    rp = zone.representative_point()
    region.check(rp.x, rp.y)
    # shortcut: вікно лише по рамці зони, без запасу — водозбір, що починається за межею, обрізано (лінії біля краю коротші/слабші); додати pad_m, якщо це важливо
    win = raster.read_geom(region, "dem", zone, max_cells=2_000_000)
    rec, order, W = _flow_tree(win.data.astype(np.float64))
    acc = [1.0] * len(rec)
    for i in reversed(order):
        r = rec[i]
        if r >= 0:
            acc[r] += acc[i]
    acc = np.asarray(acc)
    need = min_catchment_km2 * 1e6 / win.cell_area_m2
    idx = np.flatnonzero(acc >= need)
    recv = np.asarray(rec)[idx]
    idx, recv = idx[recv >= 0], recv[recv >= 0]
    if not idx.size:
        return []

    def lonlat(flat):
        r, c = np.divmod(flat, W)
        return np.stack(win.rc_to_lonlat(r - 1, c - 1), axis=-1)

    segs = shapely.linestrings(np.stack([lonlat(idx), lonlat(recv)], axis=1))
    merged = shapely.line_merge(shapely.MultiLineString(list(segs)), directed=True)
    lines = list(getattr(merged, "geoms", [merged]))
    tol = max(win.dlon, win.dlat)
    out = []
    for ln in lines:
        x, y = shapely.get_coordinates(ln)[-1]                 # нижній кінець: найбільший водозбір
        r, c = (int(np.rint(v)) + 1 for v in win.lonlat_to_rc(x, y))
        g = ln.simplify(tol).intersection(zone)
        if g.is_empty or "Line" not in g.geom_type:
            continue
        out.append({"geometry": g, "name": "лінія стоку",
                    "props": {"catchment_km2": round(float(acc[r * W + c]) * win.cell_area_m2 / 1e6, 2),
                              "length_km": round(ops.length_m(g) / 1000, 2)}})
    out.sort(key=lambda f: -f["props"]["catchment_km2"])
    return out[:limit]


def crossings(region: Region, line) -> list[dict]:
    """Де лінія перетинає воду: [{"dist_m","what": "річка"|"струмок"|"канал"|"водойма","name","bridge": bool,"ford": bool,
    "seasonal": bool | None}] уздовж лінії."""
    x0, y0 = shapely.get_coordinates(line)[0]
    region.check(x0, y0)
    to_m, _ = ops.local_proj(line)
    lm = to_m(line)
    b, lat = line.bounds, (line.bounds[1] + line.bounds[3]) / 2
    dl, dt = NEAR_M / m_per_deg_lon(lat), NEAR_M / M_PER_DEG_LAT
    tagged = vector.query(region, "roads", bbox=(b[0] - dl, b[1] - dt, b[2] + dl, b[3] + dt), where_sql=TAGGED_SQL) \
        if region.has("roads") else []
    tagged_m = [(to_m(g), p) for g, p in tagged]
    hits = []
    for g, p in vector.query(region, "water", geom=line):
        inter = g.intersection(line)
        parts = shapely.get_parts(inter)
        pts = [q if q.geom_type == "Point" else q.interpolate(0.5, normalized=True) for q in parts if not q.is_empty]
        for pt in pts:
            pm = to_m(pt)
            near = [tp for tg, tp in tagged_m if tg.distance(pm) <= NEAR_M]
            seasonal = True if _yes(p, "intermittent") or _yes(p, "seasonal") else None
            if seasonal is None and region.has("water_seasonality"):
                v = float(raster.sample(region, "water_seasonality", pt.x, pt.y)[0])
                seasonal = None if not np.isfinite(v) or v < 1 else bool(v < 12)
            hits.append({"dist_m": round(lm.project(pm)),
                         "what": WHAT.get(p["class"], "водойма" if "Polygon" in g.geom_type else "струмок"),
                         "name": p["name"], "bridge": any(_yes(tp, "bridge") for tp in near),
                         "ford": _yes(p, "ford") or any(_yes(tp, "ford") for tp in near), "seasonal": seasonal})
    hits.sort(key=lambda h: (h["dist_m"], h["what"] == "водойма"))
    out = []
    for h in hits:                                   # річка й її полігон води в тій самій точці — один перетин
        if not out or h["dist_m"] - out[-1]["dist_m"] > NEAR_M:
            out.append(h)
    return out
