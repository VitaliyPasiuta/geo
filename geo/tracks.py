"""Треки: вхід і вихід із зони, зупинки, швидкість, проходи (лінії руху), підсумок відліків.

Рядок треку — (ідентифікатор об'єкта, час datetime64, lon, lat). Вхід може бути невпорядкованим:
рядки сортуються за (об'єкт, час), рядки з NaN-координатами чи NaT відкидаються.
Час у відповідях — ISO-рядки в UTC без поясу, як у решті geo.
"""
from datetime import datetime, timezone

import numpy as np
import shapely
from pyproj import Transformer

from geo.ops import GEOD, local_proj

_EPS = 1e-9


def _prep(ids, times, lon, lat=None):
    """Відсортовані масиви: коди об'єктів, час у секундах (float), координати; і перелік значень id."""
    ids = np.asarray(ids, dtype=object)
    t = np.asarray(times, dtype="datetime64[ms]")
    ok = ~np.isnat(t)
    if lon is not None:
        lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
        ok &= np.isfinite(lon) & np.isfinite(lat)
    keys = {}
    code = np.array([keys.setdefault(x, len(keys)) for x in ids[ok]], dtype=np.int64)
    sec = t[ok].astype(np.int64) / 1000.0
    o = np.lexsort((sec, code))
    notes = [f"відкинуто рядків без часу чи координат: {int((~ok).sum())}"] if (~ok).any() else []
    xy = None if lon is None else (lon[ok][o], lat[ok][o])
    return code[o], sec[o], xy, list(keys), notes


def _iso(s):
    return datetime.fromtimestamp(round(float(s)), timezone.utc).replace(tzinfo=None).isoformat()


def _groups(code):
    """Межі суцільних блоків одного об'єкта: [(start, stop)]."""
    if not len(code):
        return []
    cut = np.flatnonzero(np.diff(code)) + 1
    return list(zip(np.r_[0, cut], np.r_[cut, len(code)]))


def _metric(lon, lat):
    """Азимутальна рівнопроміжна проєкція з центром у середній точці: x, y у метрах."""
    t = Transformer.from_crs("EPSG:4326", f"+proj=aeqd +lat_0={np.mean(lat)} +lon_0={np.mean(lon)} +datum=WGS84 +units=m",
                             always_xy=True)
    return t.transform(lon, lat)


def _num(v):
    v = float(v)
    return None if np.isnan(v) else v


def visits(ids, times, lon, lat, zone, max_gap_s=None):
    """Коли кожен об'єкт увійшов у зону-полігон і вийшов з неї.

    Між сусідніми відліками одного об'єкта перетин межі інтерполюється лінійно в метрах (час — за часткою
    довжини відрізка). Якщо проміжок між відліками більший за max_gap_s, перетин не інтерполюється: беруться
    часи відліків і ставиться "uncertain": True. Трек, що починається в зоні, — "open_start" (вхід = перший відлік),
    закінчується в зоні — "open_end" (вихід = останній відлік). Відрізок, що проходить зону наскрізь між двома
    відліками ззовні, дає вхід і вихід на тому ж відрізку.
    enter_lon / enter_lat і exit_lon / exit_lat — де це сталося: точка перетину межі, а коли взято час відліку
    (відкритий край, неточний перетин) — сам відлік.
    """
    code, t, (lon, lat), names, notes = _prep(ids, times, lon, lat)
    to_m, to_deg = local_proj(zone)
    zm = to_m(zone)
    edge = zm.boundary
    xy = shapely.get_coordinates(to_m(shapely.points(lon, lat))) if len(t) else np.empty((0, 2))
    inside = shapely.contains_xy(zm, xy[:, 0], xy[:, 1])
    out, skipped = [], 0
    for a, b in _groups(code):
        cur = None

        def start(s, p, unc, open_start=False):
            return {"id": names[code[a]], "enter": s, "p0": p, "open_start": open_start, "uncertain": unc}

        def close(v, s, p, unc, open_end=False):
            v.update(exit=s, p1=p, open_end=open_end, uncertain=v["uncertain"] or unc)
            out.append(v)

        if inside[a]:
            cur = start(t[a], xy[a], False, True)
        segs = shapely.linestrings(np.stack([xy[a:b - 1], xy[a + 1:b]], axis=1)) if b - a > 1 else []
        for k, seg in enumerate(segs):
            i = a + k
            in0, in1, t0, dt, p0, dp = inside[i], inside[i + 1], t[i], t[i + 1] - t[i], xy[i], xy[i + 1] - xy[i]
            if in0 == in1 and not seg.intersects(edge):
                continue
            if max_gap_s is not None and dt > max_gap_s:
                if in0 and not in1:
                    close(cur, t[i], xy[i], True)
                    cur = None
                elif in1 and not in0:
                    cur = start(t[i + 1], xy[i + 1], True)
                else:
                    skipped += 1  # можливий прохід наскрізь у великому проміжку: невідомо, чи був він
                continue
            parts = [p for p in shapely.get_parts(seg.intersection(zm)) if p.geom_type == "LineString" and p.length > 0]
            fr = sorted(sorted(shapely.line_locate_point(seg, shapely.points(shapely.get_coordinates(p)[[0, -1]]),
                                                         normalized=True)) for p in parts)
            for n, (f0, f1) in enumerate(fr):
                if cur is None:
                    cur = start(t0 + f0 * dt, p0 + f0 * dp, False)
                if n < len(fr) - 1 or not in1 or f1 < 1 - _EPS:
                    close(cur, t0 + f1 * dt, p0 + f1 * dp, False)
                    cur = None
            if in1 and cur is None:  # точка на самій межі або числовий промах — беремо час відліку
                cur = start(t[i + 1], xy[i + 1], False)
            elif not in1 and cur is not None:
                close(cur, t[i + 1], xy[i + 1], False)
                cur = None
        if cur is not None:
            close(cur, t[b - 1], xy[b - 1], False, True)
    ends = shapely.get_coordinates(to_deg(shapely.points([p for v in out for p in (v["p0"], v["p1"])]))) if out else []
    for k, v in enumerate(out):
        v["dwell_s"] = float(v["exit"] - v["enter"])
        v["enter"], v["exit"] = _iso(v["enter"]), _iso(v["exit"])
        # 6 знаків ≈ 0,1 м: точніше за саму інтерполяцію між відліками
        v["enter_lon"], v["enter_lat"], v["exit_lon"], v["exit_lat"] = np.round(ends[2 * k:2 * k + 2].ravel(), 6).tolist()
    unc = sum(v["uncertain"] for v in out)
    if unc:
        notes.append(f"неточних перетинів (проміжок між відліками > {max_gap_s} с): {unc}, взято часи відліків")
    if skipped:
        notes.append(f"відрізків, що перетинають зону у проміжку > {max_gap_s} с між відліками ззовні: {skipped}; "
                     "як візити не враховано")
    keys = ["id", "enter", "exit", "dwell_s", "enter_lon", "enter_lat", "exit_lon", "exit_lat", "open_start", "open_end", "uncertain"]
    return {"visits": [{k: v[k] for k in keys} for v in out], "objects": len({v["id"] for v in out}), "notes": notes}


def stops(ids, times, lon, lat, radius_m=50.0, min_duration_s=300, max_gap_s=None):
    """Зупинки: найдовші послідовності відліків одного об'єкта в межах radius_m від першого відліку послідовності,
    що тривають не менше min_duration_s. Координати зупинки — середнє відліків. Пропуск між відліками понад max_gap_s
    розриває послідовність: тиша (ніч, вимкнений пристрій) — не зупинка."""
    code, t, (lon, lat), names, _ = _prep(ids, times, lon, lat)
    if not len(t):
        return []
    x, y = _metric(lon, lat)
    out = []
    # shortcut: цикл Python O(n · довжина зупинки); для мільйонів відліків — векторизувати чи перенести в DuckDB
    for a, b in _groups(code):
        i = a
        while i < b:
            j = i + 1
            while j < b and np.hypot(x[j] - x[i], y[j] - y[i]) <= radius_m and (max_gap_s is None or t[j] - t[j - 1] <= max_gap_s):
                j += 1
            if t[j - 1] - t[i] >= min_duration_s:
                out.append({"id": names[code[i]], "start": _iso(t[i]), "end": _iso(t[j - 1]),
                            "duration_s": float(t[j - 1] - t[i]), "lon": float(lon[i:j].mean()),
                            "lat": float(lat[i:j].mean()), "n": int(j - i)})
                i = j
            else:
                i += 1
    return out


def speeds(ids, times, lon, lat, max_gap_s=None):
    """Швидкість на відрізках між сусідніми відліками (геодезична відстань / час) і підсумок на об'єкт.
    Відрізки з нульовим чи від'ємним проміжком часу (дублікати) і довші за max_gap_s (пропуски) не рахуються, про них — у notes;
    duration_s — сума врахованих відрізків."""
    code, t, (lon, lat), names, notes = _prep(ids, times, lon, lat)
    same = code[1:] == code[:-1]
    d = GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2] if len(t) > 1 else np.empty(0)
    dt = np.diff(t)
    dup = same & (dt <= 0)
    if dup.any():
        notes.append(f"відрізків із нульовим проміжком часу (дублікати відліків): {int(dup.sum())}; пропущено")
    ok = same & ~dup
    if max_gap_s is not None:
        gap = ok & (dt > max_gap_s)
        if gap.any():
            notes.append(f"відрізків із пропуском понад {max_gap_s:g} с: {int(gap.sum())}; не враховано")
        ok &= ~gap
    objs = []
    for a, b in _groups(code):
        m = ok[a:b - 1]
        v = d[a:b - 1][m] / dt[a:b - 1][m]
        objs.append({"id": names[code[a]], "n": int(b - a), "distance_m": float(d[a:b - 1][m].sum()),
                     "duration_s": float(dt[a:b - 1][m].sum()),
                     "speed_median_mps": _num(np.median(v)) if len(v) else None,
                     "speed_p95_mps": _num(np.percentile(v, 95)) if len(v) else None})
    return {"objects": objs, "notes": notes}


def paths(ids, times, lon, lat, max_gap_s=None):
    """Проходи: суцільні відрізки руху кожного об'єкта. Трек ріжеться там, де проміжок між сусідніми відліками
    більший за max_gap_s; відлік, що лишився сам, проходу не утворює.
    objects — підсумок на об'єкт: n — усі його відліки, distance_m (геодезична) і duration_s — сума відрізків
    усередині проходів, start / end — перший і останній відлік. runs — проходи в порядку (об'єкт, час) з масивами
    вершин lon, lat, t (секунди епохи UTC)."""
    code, t, (lon, lat), names, notes = _prep(ids, times, lon, lat)
    link = code[1:] == code[:-1]
    dt = np.diff(t)
    if max_gap_s is not None:
        link &= dt <= max_gap_s
    d = GEOD.inv(lon[:-1], lat[:-1], lon[1:], lat[1:])[2] if len(t) > 1 else np.empty(0)
    dist, dur = (np.bincount(code[:-1][link], weights=w[link], minlength=len(names)) for w in (d, dt))
    objs = [{"id": names[code[a]], "n": int(b - a), "distance_m": float(dist[code[a]]), "duration_s": float(dur[code[a]]),
             "start": _iso(t[a]), "end": _iso(t[b - 1])} for a, b in _groups(code)]
    cut = np.flatnonzero(~link) + 1
    a, b = np.r_[0, cut], np.r_[cut, len(t)]
    run = b - a > 1
    runs = [{"id": names[code[i]], "lon": lon[i:j], "lat": lat[i:j], "t": t[i:j]} for i, j in zip(a[run], b[run])]
    lone = int((b - a == 1).sum())
    if lone:
        notes.append(f"відліків, що не утворюють проходу (єдиний відлік об'єкта або сам між пропусками): {lone}")
    return {"objects": objs, "runs": runs, "notes": notes}


def thin(runs, max_objects, max_vertices):
    """Проходи paths() у межах лімітів карти: об'єктів не більше max_objects (спершу ті, що мають найбільше відліків
    у проходах), вершин разом не більше max_vertices — кожна stride-та вершина, кінці кожного проходу лишаються.
    → {"runs": [{id, n — відліків до проріджування, lon, lat, t}], "objects", "objects_total", "stride", "skipped"}."""
    fixes = {}
    for r in runs:
        fixes[r["id"]] = fixes.get(r["id"], 0) + len(r["t"])
    top = set(sorted(fixes, key=lambda k: -fixes[k])[:max_objects])
    runs = [r for r in runs if r["id"] in top]
    m = np.array([len(r["t"]) for r in runs], dtype=np.int64)
    skipped = max(0, len(runs) - max_vertices // 2)
    if skipped:   # кожен прохід — щонайменше два кінці: коли й так не вміщаються, лишаються найдовші
        ix = np.sort(np.argsort(-m, kind="stable")[:max_vertices // 2])
        runs, m = [runs[i] for i in ix], m[ix]
    lo, hi = 1, max(1, int(m.max()) - 1) if len(m) else 1
    while lo < hi:   # найменший крок, з яким вершин ≤ max_vertices: зі зростанням кроку їх лише меншає
        k = (lo + hi) // 2
        if (-(-(m - 1) // k)).sum() + len(m) <= max_vertices:
            hi = k
        else:
            lo = k + 1
    out = []
    for r, n in zip(runs, m.tolist()):
        ix = np.r_[np.arange(0, n - 1, lo), n - 1]
        out.append({"id": r["id"], "n": n, **{c: r[c][ix] for c in ("lon", "lat", "t")}})
    return {"runs": out, "objects": len({r["id"] for r in out}), "objects_total": len(fixes), "stride": lo, "skipped": skipped}


def summary(ids, times):
    """Чи це справді треки і який max_gap_s обрати: кількість об'єктів і рядків, медіана відліків на об'єкт,
    медіанний проміжок між відліками одного об'єкта, діапазон часу."""
    code, t, _, names, notes = _prep(ids, times, None)
    dt = np.diff(t)[code[1:] == code[:-1]]
    counts = np.bincount(code) if len(code) else np.empty(0)
    return {"objects": len(names), "rows": int(len(t)),
            "rows_per_object_median": float(np.median(counts)) if len(counts) else None,
            "median_interval_s": float(np.median(dt)) if len(dt) else None,
            "time_range": [_iso(t.min()), _iso(t.max())] if len(t) else None,
            "notes": notes}
