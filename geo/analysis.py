"""Порівняння вибірок набору даних (compare) і пошук відхилень у таблиці «ключ × ключ/час» (outliers).

Збирає підрахунки з DuckDB (geo.tables) за ключами GeoService._key_fns і передає їх у geo.stats.
Відповідь не росте з даними: лише підсумок і найбільші розриви, повна таблиця — через aggregate(path=...)."""
import datetime as dt
import json
import math
import uuid

import numpy as np
import shapely
from shapely.geometry import mapping

from . import keys as K, ops, stats
from .service import _step, clean

_GROUP_FIELDS = ("name", "within", "where", "time_from", "time_to", "background_step_m")
_EXPOSURES = ("auto", "area", "days", "none")
_UNIT = {"area": "км²", "days": "доба з даними"}
_MAX_KEYS = 10_000
_MAX_CELLS = 200_000
_TOP_ROWS = 50
_BUCKETS = {"hour": dt.timedelta(hours=1), "day": dt.timedelta(days=1), "week": dt.timedelta(days=7), "month": None}
_VIEW_ALPHA = 0.05     # поріг q для «значущої» зміни на карті
_LOG2_CLIP = 3.0       # шкала зміни на карті: від ÷8 до ×8
_VIEW_CELLS = 1000     # відхилень на карті щонайбільше
_VIEW_MARKS = 200      # позначок на шкалі часу щонайбільше


def _key(r):
    return r[0] if len(r) == 1 else " | ".join(map(str, r))


def _counts(t, name, labels, fns, f, tz) -> dict:
    """{значення ключа: кількість}; без ключів — один ключ "_all"."""
    res = t.aggregate(name, labels, tz=tz, extra=fns or None, limit=_MAX_KEYS + 1, **f)
    if res["total_groups"] > _MAX_KEYS:
        raise ValueError(f"ключ дає {res['total_groups']} значень — більше за {_MAX_KEYS}; візьміть грубіший ключ")
    if not labels:
        return {"_all": res["count"]}
    return {_key(r[:-1]): int(r[-1]) for r in res["rows"]}


def _coverage(t, name, tcol, f, tz) -> dict:
    """Покриття вибірки: рядків, діб із даними (у поясі tz), часовий діапазон."""
    if not tcol:
        return {"rows": t.aggregate(name, [], **f)["count"]}
    # a day counts as observed when the dataset has any row that day — not only rows of this group (rare or clumped
    # events would otherwise get fewer days and an inflated rate)
    seen = {**f, "where": None, "zone": None}
    d = t.aggregate(name, ["time:day"], limit=1, tz=tz, **seen)
    lo, hi = (t.aggregate(name, [], measure=tcol, agg=a, tz=tz, **seen)["rows"][0][0] for a in ("min", "max"))
    return {"rows": t.aggregate(name, [], tz=tz, **f)["count"], "days_with_data": d["total_groups"], "time_range": [lo, hi]}


def _ids(t, name, col, f, tz) -> list:
    return [v for v in t.values(name, [col], tz=tz, **f)[col].tolist() if v is not None and v == v]


def _spatial(key, param) -> dict:
    """Ключ для карти: лише along і zone мають полігони значень."""
    if not isinstance(key, dict) or key.get("key") not in ("along", "zone"):
        raise ValueError(f'show=True: {param} — один просторовий ключ {{"key": "along", ...}} або {{"key": "zone", ...}}; '
                         "інші ключі не мають полігонів для карти")
    return key


def _shapes(svc, m) -> list:
    """Опис просторового ключа (з _key_fns) → [(значення ключа, геометрія, властивості)] для кожного значення."""
    if m["key"] == "along":   # ті самі ділянки й мітки початку, що в GeoService._along_cells
        return [(start, poly, {"from_m": a, "to_m": b}) for (a, b), (start, poly) in
                zip(K.bins(m["length_m"], m["step_m"]), K.along_bins(svc._geom(m["of"]), m["step_m"], m["max_offset_m"]))]
    return [(z, svc._geom(z), {}) for z in m["of"]]


def _view(svc, meta, shapes, recipe) -> dict:
    """[(геометрія, властивості)] → відображення GeoJSON на сцені; повертає його опис."""
    feats = [{"type": "Feature", "properties": p, "geometry": mapping(g)} for g, p in shapes]
    body = json.dumps(clean({"type": "FeatureCollection", "features": feats}), ensure_ascii=False).encode()
    return svc._add_view({**meta, "bounds": shapely.total_bounds([g for g, _ in shapes]).tolist()}, body, "application/geo+json", recipe)


def _log2(num, den):
    """log2(num / den) у межах ±_LOG2_CLIP: поява з нуля — верхня межа, спад до нуля — нижня; 0 / 0 чи невідоме — None."""
    if num is None or den is None or not (num or den):
        return None
    return _LOG2_CLIP if not den else -_LOG2_CLIP if not num else max(-_LOG2_CLIP, min(_LOG2_CLIP, math.log2(num / den)))


def _change_view(svc, source, out, rows, specs, m, recipe, tz) -> dict:
    """Зміна між двома вибірками на карті: полігон на кожне значення ключа (і без рядків), відношення до опорної й q."""
    kind = "rate" if all(g["exposure"] is not None for g in out["groups"]) else "share"
    names = [out["reference"]] + [g["name"] for g in out["groups"] if g["name"] != out["reference"]]
    row = {r["key"]: r for r in rows}
    shapes = []
    for key, geom, extra in _shapes(svc, m):
        r = row.get(key, {})
        q = r.get("q")
        shapes.append((geom, {"key": key, "ratio": r.get(f"{kind}_ratio"), "log2": _log2(r.get(kind), r.get(f"ref_{kind}")), "q": q,
                              "significant": q is not None and q < _VIEW_ALPHA, "count": r.get("count", 0),
                              "ref_count": r.get("ref_count", 0), **extra}))
    spec = {s["name"]: s for s in specs}
    periods = [svc.tables.window_s(source, s["time_from"], s["time_to"], tz) if s["bg"] is None and (s["time_from"] or s["time_to"])
               else None for s in (spec[n] for n in names)]
    return _view(svc, {"dataset": source, "mode": "change", "n": sum(g["total"] for g in out["groups"]), "ratio_kind": kind,
                       "groups": names, "periods": periods, "alpha": _VIEW_ALPHA, "flagged": sum(p["significant"] for _, p in shapes),
                       "title": f"{source}: зміна «{names[1]}» відносно «{names[0]}»"}, shapes, recipe)


def compare(svc, source, groups, by=None, within=None, where=None, time_from=None, time_to=None, exposure="auto",
            reference=None, id=None, tz="UTC", show=False) -> dict:
    """Кілька вибірок одного набору за тими самими ключами → частки, інтенсивності, відношення до опорної (geo.stats.compare).

    Вибірка {name, within?, where?, time_from?, time_to?} успадковує верхні фільтри й перекриває їх; з background_step_m —
    рівномірні точки її зони (тло: очікуване за площею). exposure: area — км² зони, days — доби, у які є хоч один рядок
    (не календарні), none — лише частки; auto — за тим, чим відрізняються вибірки. show — зміну на карту (відображення
    «change»): рівно дві вибірки й один ключ along або zone."""
    t = svc.tables
    if not isinstance(groups, list) or not 2 <= len(groups) <= 6:
        raise ValueError("groups — список із 2…6 вибірок {name, within?, where?, time_from?, time_to?, background_step_m?}")
    if show:
        if len(groups) != 2:
            raise ValueError(f"show=True малює зміну між двома вибірками: у groups має бути рівно 2, а не {len(groups)}")
        by = _spatial(by[0] if isinstance(by, list) and len(by) == 1 else by, "by")
    if exposure not in _EXPOSURES:
        raise ValueError(f"невідома експозиція «{exposure}»; доступні: {', '.join(_EXPOSURES)}")
    card = t.card(source)
    tcol = card["time_column"]
    base = {"within": within, "where": where, "time_from": time_from, "time_to": time_to}
    specs = []
    for g in groups:
        if not isinstance(g, dict) or not isinstance(g.get("name"), str) or not g["name"]:
            raise ValueError("кожна вибірка — об'єкт із непорожньою назвою name")
        extra = set(g) - set(_GROUP_FIELDS)
        if extra:
            raise ValueError(f"вибірка «{g['name']}» має невідомі поля {sorted(extra)}; доступні: {', '.join(_GROUP_FIELDS)}")
        s = {**base, **{k: g[k] for k in base if k in g}, "name": g["name"], "bg": g.get("background_step_m")}
        if s["bg"] is None and (s["time_from"] or s["time_to"]) and not tcol:
            raise ValueError(f"у наборі «{source}» немає часового стовпця: вибірки за часом (time_from / time_to) неможливі")
        if s["bg"] is not None and s["within"] is None:
            raise ValueError(f"тло «{g['name']}» потребує зони within")
        s["zone"] = svc._zone(s["within"], None, None)
        specs.append(s)
    if len({s["name"] for s in specs}) < len(specs):
        raise ValueError("назви вибірок мають бути різні")

    notes = []
    data = [s for s in specs if s["bg"] is None]
    zones_differ = len({repr(s["within"]) for s in specs}) > 1
    times_differ = len({(s["time_from"], s["time_to"]) for s in data}) > 1
    mode = exposure
    if mode == "auto":
        mode = "none" if len(data) < len(specs) else "area" if zones_differ else "days" if times_differ else "none"
        if mode == "area" and times_differ:
            notes.append("Вибірки відрізняються і зоною, і часом: нормовано лише на площу.")
    if mode == "area" and any(s["zone"] is None for s in specs):
        raise ValueError("exposure=area потребує зони within у кожній вибірці")
    if mode == "days" and (not tcol or len(data) < len(specs)):
        raise ValueError("exposure=days потребує часового стовпця й вибірок без тла")

    labels, fns, meta = svc._key_fns(by) if by else ([], {}, {})
    built, ids = [], {}
    for s in specs:
        f = {"where": s["where"], "time_from": s["time_from"], "time_to": s["time_to"], "zone": s["zone"]}
        if s["bg"] is not None:
            lon, lat = K.background(s["zone"], _step(s["bg"]))
            tmp = f"_bg_{uuid.uuid4().hex}"   # таблиці спільні для всіх сеансів
            try:
                t.add_points(tmp, lon, lat)
                counts = _counts(t, tmp, labels, fns, {}, tz)
            finally:
                t.drop(tmp)
            cov = {"rows": len(lon), "background_step_m": _step(s["bg"])}
        else:
            counts = _counts(t, source, labels, fns, f, tz)
            cov = _coverage(t, source, tcol, f, tz)
            if id:
                ids[s["name"]] = _ids(t, source, id, f, tz)
        exp = {"area": ops.area_m2(s["zone"]) / 1e6 if s["zone"] is not None else None,
               "days": cov.get("days_with_data")}.get(mode)
        if mode != "none" and not exp:
            notes.append(f"У вибірці «{s['name']}» немає даних для нормування: порівнюються лише частки.")
            exp = None
        built.append({"name": s["name"], "counts": counts, "exposure": exp, "exposure_unit": _UNIT.get(mode) if exp else None,
                      "coverage": cov})

    out = stats.compare(built, reference)
    ref = out["reference"]
    if len(out["rows"]) > _TOP_ROWS:
        out["notes"].append(f"Показано {_TOP_ROWS} з {len(out['rows'])} рядків із найбільшим і найнадійнішим розривом; "
                            "повна таблиця — geo_aggregate з path.")
    rows = out["rows"]
    out["rows_total"], out["rows"] = len(rows), rows[:_TOP_ROWS]
    if id:
        if ref not in ids:
            raise ValueError("опорна вибірка для id не може бути тлом")
        out["ids"] = [{"group": n, **stats.id_diff(ids[ref], v)} for n, v in ids.items() if n != ref]
        notes.append(f"Об'єкти за колонкою «{id}»: not_seen — не зафіксовані у вибірці, а не зниклі.")
    elif card.get("object_id_candidates"):
        cands = ", ".join(c["column"] for c in card["object_id_candidates"])
        notes.append(f"Схожі на ідентифікатор об'єкта колонки: {cands}. Задайте id=<колонка>, щоб побачити нові, "
                     "не зафіксовані й сталі об'єкти (автоматично не застосовується).")
    if not tcol:
        notes.append("У наборі немає часового стовпця: нормування на доби неможливе.")
    res = {**out, "source": source, "keys": {"columns": labels or ["_all"], "meta": meta}, "exposure": mode,
           "basis": {"id": id or None, "time": tcol, "exposure": mode, "notes": notes}}
    if show:   # з усіх рядків, а не з перших _TOP_ROWS
        res["view"] = _change_view(svc, source, out, rows, specs, meta[labels[0]], {
            "name": source, "where": where, "zone": svc._zone(within, None, None), "time_from": time_from, "time_to": time_to, "tz": tz}, tz)
    return res


def _time_index(labels, unit):
    """Числовий час кошиків: доби (години для time:hour) від першого кошика."""
    t = np.array(labels, dtype="datetime64[s]").astype("int64")
    return (t - t[0]) / (3600.0 if unit == "hour" else 86400.0)


def _bucket(svc, source, label, unit, tz) -> list:
    """Кошик часу з міткою label (місцевий час поясу tz) → [початок, кінець) у секундах епохи UTC. Кінець — мітка наступного
    кошика за календарем: місяці й доби переходу на літній час мають різну довжину."""
    a = dt.datetime.fromisoformat(label)
    b = (a.replace(day=1) + dt.timedelta(days=32)).replace(day=1) if unit == "month" else a + _BUCKETS[unit]
    return [int(svc.tables.wall_s(source, x.isoformat(), tz)) for x in (a, b)]


def _outliers_view(svc, source, cells, out, m, unit, recipe, tz):
    """Відхилення на карті: полігон рядка на кожну знайдену клітину з її кошиком часу [t, t1); marks — позначки для шкали
    часу, по одній на кошик (найсильніше відхилення в ньому). Нема чого малювати → None і примітка."""
    shape = {k: (g, extra) for k, g, extra in _shapes(svc, m)}
    span, shapes, marks = {}, [], {}
    for c in cells:   # за спаданням |z|
        if c["col"] is None or len(shapes) == _VIEW_CELLS:   # рядки без часу не мають кошика
            continue
        if c["col"] not in span:
            span[c["col"]] = _bucket(svc, source, c["col"], unit, tz)
        (g, extra), (t, t1) = shape[c["row"]], span[c["col"]]
        shapes.append((g, {**{k: c[k] for k in ("row", "col")}, "t": t, "t1": t1,
                           **{k: c[k] for k in ("observed", "expected", "ratio", "z", "q")}, **extra}))
        marks.setdefault((t, t1), c["ratio"])
    if not shapes:
        out["notes"].append("Відхилень для карти немає: відображення не створено.")
        return None
    if len(shapes) < out["flagged"]:
        out["notes"].append(f"На карті {len(shapes)} з {out['flagged']} відхилень із найбільшим |z| (щонайбільше {_VIEW_CELLS}; "
                            "клітини рядків без часу не малюються).")
    return _view(svc, {"dataset": source, "mode": "outliers", "n": len(shapes), "tested": out["tested"],
                       "marks": sorted([t, t1, r] for (t, t1), r in list(marks.items())[:_VIEW_MARKS]),
                       "title": f"{source}: відхилення"}, shapes, recipe)


def outliers(svc, source, rows, cols, within=None, where=None, time_from=None, time_to=None, tz="UTC",
             min_expected=5.0, alpha=0.05, top=20, trend=False, show=False) -> dict:
    """Клітини таблиці «rows × cols» (по одному ключу), що відхиляються від очікуваного за підсумками рядка й стовпця
    (geo.stats.outliers, поправка БГ). З trend=True і часовим cols — ще й тренд кожного рядка (Манн–Кендалл).
    show — знайдені клітини на карту (відображення «outliers»): rows — ключ along або zone, cols — кошик часу."""
    for k, n in ((rows, "rows"), (cols, "cols")):
        if not isinstance(k, (str, dict)):
            raise ValueError(f"{n} — один ключ: колонка, time:* або об'єкт-ключ")
    unit = cols[5:] if isinstance(cols, str) and cols.startswith("time:") else None
    if trend and unit not in _BUCKETS:
        raise ValueError("trend=True потребує часового cols: time:hour, time:day, time:week або time:month")
    if show:
        _spatial(rows, "rows")
        if unit not in _BUCKETS:
            raise ValueError("show=True: cols — кошик часу time:hour, time:day, time:week або time:month (клітина на карті має свій період)")
    labels, fns, meta = svc._key_fns([rows, cols])
    tcol = svc.tables.card(source)["time_column"]
    zone = svc._zone(within, None, None)
    res = svc.tables.aggregate(source, labels, where=where, time_from=time_from, time_to=time_to, zone=zone,
                               limit=_MAX_CELLS + 1, tz=tz, extra=fns or None)
    srt = lambda vs: sorted(set(vs), key=lambda v: (v is None, v))
    rv, cv = srt(r[0] for r in res["rows"]), srt(r[1] for r in res["rows"])
    if res["total_groups"] > _MAX_CELLS or len(rv) * len(cv) > _MAX_CELLS:
        raise ValueError(f"таблиця {len(rv)} × {len(cv)} — понад {_MAX_CELLS} клітин; візьміть грубіші ключі або звузьте вибірку")
    ri, ci = {v: i for i, v in enumerate(rv)}, {v: i for i, v in enumerate(cv)}
    table = np.zeros((len(rv), len(cv)))
    for r in res["rows"]:
        table[ri[r[0]], ci[r[1]]] = r[2]
    out = stats.outliers(rv, cv, table, min_expected=min_expected, alpha=alpha, top=int(top), keep=_VIEW_CELLS if show else None)
    kept = out.pop("kept", None)   # у відповіді top клітин, на карті — усі знайдені (до _VIEW_CELLS): один прохід статистики
    notes = []
    if unit:
        notes.append("Стовпці — лише кошики часу, у яких є дані: пропуск у наборі не рахується нулем.")
    if trend and len(cv) > 0:
        tr = stats.trends(rv, _time_index(cv, unit), table, alpha=alpha)
        found = sorted((r for r in tr if r["direction"] != "без тренду"), key=lambda r: r["q"])
        out["trends"], out["trends_tested"], out["trends_found"] = found[:int(top)], len(tr), len(found)
    if show:
        out["view"] = _outliers_view(svc, source, kept, out, meta[labels[0]], unit, {
            "name": source, "where": where, "zone": zone, "time_from": time_from, "time_to": time_to, "tz": tz}, tz)
    return {**out, "source": source, "keys": {"rows": labels[0], "cols": labels[1], "meta": meta},
            "shape": [len(rv), len(cv)], "total": int(table.sum()),
            "basis": {"time": tcol, "tz": tz, "min_expected": min_expected, "alpha": alpha, "notes": notes}}
