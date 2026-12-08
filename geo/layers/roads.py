"""Маршрут дорогами: найкоротший шлях у мережі доріг району (шар roads, OSM).

Вузли мережі — вершини ліній; дороги з'єднані там, де мають спільну вершину (як вузли OSM на перехрестях).
Початок і кінець прив'язуються до найближчої точки найближчої дороги.
shortcut: вага ребра — лише довжина, без швидкостей, одностороннього руху й заборон поворотів;
для автомобільної навігації підключити рушій маршрутизації (Valhalla, OSRM).
"""
from __future__ import annotations
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Point
from .. import ops
from . import vector
from .raster import M_PER_DEG_LAT, m_per_deg_lon
from .region import Region

MODES = ("drive", "walk")
FOOT_ONLY = {"path", "footway", "steps", "pedestrian", "cycleway", "bridleway", "corridor", "platform"}   # не для mode="drive"
NOT_BUILT = {"proposed", "construction", "abandoned", "razed", "planned"}
MARGIN_M = 3000.0   # запас рамки пошуку довкола a і b, щонайменше; для далеких точок — відстань між ними


def route(region: Region, a, b, mode: str = "drive", avoid=None) -> dict:
    """a, b — (lon, lat); avoid — полігон(и) в градусах, якими маршрут не йде (ребра доріг, що їх перетинають, викидаються).
    → geometry (LineString, градуси), straight_m, snap_m [від a, від b до дороги], classes, bridges."""
    if mode not in MODES:
        raise ValueError(f"невідомий mode={mode!r}; доступні: {', '.join(MODES)}")
    straight = ops.distance_m(Point(a), Point(b))
    m = max(MARGIN_M, straight)
    dlon, dlat = m / m_per_deg_lon((a[1] + b[1]) / 2), m / M_PER_DEG_LAT
    bbox = (min(a[0], b[0]) - dlon, min(a[1], b[1]) - dlat, max(a[0], b[0]) + dlon, max(a[1], b[1]) + dlat)
    if avoid is not None:   # об'їзд може вийти за рамку довкола a і b: беремо дороги й довкола зони
        z = avoid.bounds
        bbox = (min(bbox[0], z[0] - dlon), min(bbox[1], z[1] - dlat), max(bbox[2], z[2] + dlon), max(bbox[3], z[3] + dlat))
    skip = NOT_BUILT | (FOOT_ONLY if mode == "drive" else set())
    feats = [(g, p) for g, p in vector.query(region, "roads", bbox=bbox) if p.get("class") not in skip]
    if not feats:
        raise ValueError("біля цих точок у шарі доріг нічого немає" + (" для mode=drive; спробуйте mode=walk" if mode == "drive" else ""))
    geoms, part = shapely.get_parts([g for g, _ in feats], return_index=True)
    lines = [(g, feats[i][1]) for g, i in zip(geoms, part) if g.geom_type == "LineString" and shapely.get_num_coordinates(g) >= 2]
    deg = np.array([g for g, _ in lines])
    to_m, to_deg = ops.local_proj(LineString([a, b]))
    met = to_m(deg)

    # вузли: однакові координати (до 1e-7°) — один вузол
    xy, owner = shapely.get_coordinates(met, return_index=True)
    ll, node = np.unique(np.round(shapely.get_coordinates(deg), 7), axis=0, return_inverse=True)
    node = node.ravel()
    n = len(ll)
    inner = np.flatnonzero(owner[:-1] == owner[1:])              # пари сусідніх вершин однієї лінії
    u, v, line = node[inner], node[inner + 1], owner[inner]
    w = np.hypot(*(xy[inner + 1] - xy[inner]).T)
    ok = u != v
    avoid_m = to_m(avoid) if avoid is not None else None
    if avoid_m is not None:
        ok &= ~shapely.intersects(shapely.linestrings(np.stack([xy[inner], xy[inner + 1]], axis=1)), avoid_m)
    crosses = lambda p, q: avoid_m is not None and LineString([p, q]).intersects(avoid_m)   # noqa: E731 — шматок відрізка через зону
    u, v, w, line = u[ok], v[ok], w[ok], line[ok]
    # паралельні ребра між тими самими вузлами: лишаємо найкоротше (матриця їх склала б)
    key = np.minimum(u, v) * (n + 2) + np.maximum(u, v)
    order = np.lexsort((w, key))
    keep = order[np.unique(key[order], return_index=True)[1]]
    u, v, w, line = u[keep], v[keep], w[keep], line[keep]

    tree = shapely.STRtree(met)
    ends, snap, extra, qm = [], [], [], []      # qm — точки на дорозі в метрах; ends: (номер лінії, відстань уздовж неї, точка на дорозі в градусах)
    first = np.concatenate([[0], np.cumsum(shapely.get_num_coordinates(met))[:-1]])   # індекс першої вершини лінії в xy
    for k, p in enumerate((a, b)):
        pm = to_m(Point(p))
        i = int(tree.nearest(pm))
        s = float(met[i].project(pm))
        q = met[i].interpolate(s)
        snap.append(float(q.distance(pm)))
        c = xy[first[i]:first[i] + shapely.get_num_coordinates(met[i])]
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
        j = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(c) - 2))
        ends.append((i, j, s, to_deg(q)))
        for end, d in ((j, s - cum[j]), (j + 1, cum[j + 1] - s)):   # точка на дорозі ділить свій відрізок на два ребра
            if not crosses(q.coords[0], c[end]):
                extra.append((n + k, node[first[i] + end], max(float(d), 0.0), i))
        qm.append(q.coords[0])
    if ends[0][:2] == ends[1][:2] and not crosses(*qm):   # обидві точки на одному відрізку: прямий шлях уздовж нього
        extra.append((n, n + 1, abs(ends[0][2] - ends[1][2]), ends[0][0]))
    if not extra:
        raise ValueError("дороги між цими точками в даних не з'єднані в обхід заданих зон")
    eu, ev, ew, el = (np.array(x) for x in zip(*extra))
    u, v, w, line = np.concatenate([u, eu]), np.concatenate([v, ev]), np.concatenate([w, ew]), np.concatenate([line, el])

    # +1e-9: нульове ребро (точка рівно на вершині) розріджена матриця викинула б
    graph = coo_matrix((w + 1e-9, (u, v)), shape=(n + 2, n + 2)).tocsr()
    dist, pred = dijkstra(graph, directed=False, indices=n, return_predecessors=True)
    if not np.isfinite(dist[n + 1]):
        raise ValueError("дороги між цими точками в даних не з'єднані" + (" в обхід заданих зон" if avoid is not None else "")
                         + (" для mode=drive; спробуйте mode=walk" if mode == "drive" else ""))
    path = [n + 1]
    while path[-1] != n:
        path.append(int(pred[path[-1]]))
    path.reverse()

    pts = np.vstack([ll, shapely.get_coordinates(ends[0][3]), shapely.get_coordinates(ends[1][3])])
    edge = {(min(x, y), max(x, y)): (z, l) for x, y, z, l in zip(u.tolist(), v.tolist(), w.tolist(), line.tolist())}
    by, used = {}, set()
    for x, y in zip(path, path[1:]):
        z, l = edge[(min(x, y), max(x, y))]
        cls = lines[l][1].get("class") or "інше"
        by[cls] = by.get(cls, 0.0) + z
        used.add(l)
    bridges = sum(str(lines[l][1].get("bridge") or "no").lower() not in ("no", "0", "false") for l in used)
    coords = pts[path]
    coords = coords[np.concatenate([[True], np.any(np.diff(coords, axis=0) != 0, axis=1)])]   # без повторів сусідніх точок
    if len(coords) < 2:
        raise ValueError("a і b прив'язалися до однієї точки дороги — маршрут нульової довжини")
    return {"geometry": LineString(coords), "mode": mode, "straight_m": round(straight), "snap_m": [round(s) for s in snap],
            "classes": [{"class": c, "km": round(z / 1000, 2)} for c, z in sorted(by.items(), key=lambda kv: -kv[1])], "bridges": bridges}
