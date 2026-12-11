"""Статистика порівнянь і відхилень над готовими підрахунками: без DuckDB і геометрії, лише numpy/scipy."""
import math

import numpy as np
from scipy import stats

_SAMPLE = 20
_SMALL = 5


def _f(x):
    """Число для JSON: python float, NaN і нескінченність → None."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _bh(p):
    """q-значення Бенджаміні–Гохберга; None лишається None."""
    idx = [i for i, v in enumerate(p) if v is not None]
    q = [None] * len(p)
    if idx:
        for i, v in zip(idx, stats.false_discovery_control([p[i] for i in idx])):
            q[i] = _f(v)
    return q


def _div(a, b):
    return a / b if b else None


def _p_shares(a, ta, b, tb):
    """Чи відрізняються частки a/ta і b/tb: хі-квадрат, а за малих очікуваних — точний тест Фішера."""
    table = np.array([[a, ta - a], [b, tb - b]], dtype=float)
    if table[:, 1].sum() == 0 or table[:, 0].sum() == 0:
        return 1.0
    if expected(table).min() < _SMALL:
        return float(stats.fisher_exact(table.astype(int))[1])
    return float(stats.chi2_contingency(table)[1])


def compare(groups: list[dict], reference: str | None = None) -> dict:
    """Порівняти вибірки за ключами з опорною (типово першою).

    Для кожного ключа й кожної вибірки, крім опорної: кількість, частка, інтенсивність (на одиницю
    експозиції), відношення часток та інтенсивностей до опорної, різниця, p і q (поправка БГ на всі рядки).
    З експозицією в обох — умовний точний тест Пуассона двох інтенсивностей, інакше — тест часток.
    Рядки впорядковано за |ln відношення| / його стандартну похибку: великий і надійний розрив — першим."""
    if len(groups) < 2:
        raise ValueError("потрібно щонайменше дві вибірки")
    names = [g["name"] for g in groups]
    ref_name = names[0] if reference is None else reference
    if ref_name not in names:
        raise ValueError(f"нема вибірки {ref_name!r}")
    for g in groups:
        if any(v < 0 for v in g["counts"].values()):
            raise ValueError(f"від'ємна кількість у вибірці {g['name']!r}")
        if g.get("exposure") is not None and not g["exposure"] > 0:
            raise ValueError(f"експозиція вибірки {g['name']!r} має бути додатною")
    ref = groups[names.index(ref_name)]
    keys = list(dict.fromkeys(k for g in groups for k in g["counts"]))
    totals = {g["name"]: int(sum(g["counts"].values())) for g in groups}
    notes = []
    if any(g.get("exposure") is None for g in groups):
        notes.append("Не для всіх вибірок задано експозицію (км, км², доби з даними): порівнюються лише частки, не інтенсивності.")
    elif len({g.get("exposure_unit") for g in groups}) > 1:
        notes.append("Експозиції вибірок у різних одиницях: відношення інтенсивностей не має сенсу.")

    rows = []
    ea, ta = ref.get("exposure"), totals[ref_name]
    for g in groups:
        if g is ref:
            continue
        eb, tb = g.get("exposure"), totals[g["name"]]
        by_rate = ea is not None and eb is not None
        for k in keys:
            a, b = int(ref["counts"].get(k, 0)), int(g["counts"].get(k, 0))
            sa, sb = _div(a, ta), _div(b, tb)
            ra, rb = (a / ea, b / eb) if by_rate else (None, None)
            if by_rate:
                p = float(stats.binomtest(b, a + b, eb / (ea + eb)).pvalue) if a + b else 1.0
                # +0.5: відношення лишається скінченним за нуля в одній із вибірок
                log_r = math.log((b + 0.5) / eb) - math.log((a + 0.5) / ea)
            else:
                p = _p_shares(a, ta, b, tb) if ta and tb else None
                log_r = math.log((b + 0.5) / (tb + 1)) - math.log((a + 0.5) / (ta + 1))
            rows.append({
                "key": k, "group": g["name"], "count": b, "share": _f(sb), "rate": _f(rb),
                "ref_count": a, "ref_share": _f(sa), "ref_rate": _f(ra),
                "share_ratio": _f(_div(sb, sa)) if sb is not None and sa is not None else None,
                "rate_ratio": _f(_div(rb, ra)) if by_rate else None,
                "difference": _f(rb - ra if by_rate else (sb - sa if sb is not None and sa is not None else None)),
                "p": _f(p),
                "_score": abs(log_r) / math.sqrt(1 / (a + 0.5) + 1 / (b + 0.5)),
            })
    for r, q in zip(rows, _bh([r["p"] for r in rows])):
        r["q"] = q
    rows.sort(key=lambda r: -r.pop("_score"))
    small = sum(1 for r in rows if r["count"] + r["ref_count"] < _SMALL)
    if small:
        notes.append(f"У {small} рядках разом менше {_SMALL} подій: відношення там ненадійні.")
    return {
        "groups": [{"name": g["name"], "total": totals[g["name"]], "exposure": _f(g.get("exposure")),
                    "exposure_unit": g.get("exposure_unit"), "coverage": g.get("coverage")} for g in groups],
        "rows": rows, "reference": ref_name, "notes": notes,
    }


def _plain(v):
    return v.item() if hasattr(v, "item") else v


def id_diff(ids_a, ids_b) -> dict:
    """Об'єкти за ідентифікатором: нові в другій вибірці, не зафіксовані в ній, сталі.
    «Не зафіксовано», а не «зник»: відсутність спостереження не доводить відсутності об'єкта."""
    a, b = {_plain(v) for v in ids_a}, {_plain(v) for v in ids_b}
    parts = {"new": b - a, "not_seen": a - b, "persisted": a & b}
    out = {k: len(v) for k, v in parts.items()}
    out.update({f"{k}_sample": sorted(v, key=str)[:_SAMPLE] for k, v in parts.items()})
    return out


def expected(table: np.ndarray) -> np.ndarray:
    """Очікувані значення за незалежності: підсумок рядка × підсумок стовпця / загалом."""
    t = np.asarray(table, dtype=float)
    total = t.sum()
    return np.outer(t.sum(axis=1), t.sum(axis=0)) / total if total else np.zeros_like(t)


def _poisson_p(k, mu):
    """Точне двобічне p для спостереження k за Пуассона з середнім mu (подвоєний менший хвіст)."""
    return min(1.0, 2 * min(stats.poisson.cdf(k, mu), stats.poisson.sf(k - 1, mu)))


def outliers(row_labels, col_labels, counts: np.ndarray, min_expected=5.0, alpha=0.05, top=20, keep=None) -> dict:
    """Клітини, що відхиляються від моделі «рядок × стовпець»: сталий ритм за стовпцями і завжди
    жвавий рядок аномаліями не є. Клітини з очікуваним < min_expected не перевіряються.
    keep — ще й перші keep знайдених клітин окремим полем "kept" (для карти), щоб не рахувати все вдруге заради більшого top."""
    obs = np.asarray(counts, dtype=float)
    exp = expected(obs)
    test = exp >= min_expected
    cells = []
    for i, j in zip(*np.nonzero(test)):
        o, e = obs[i, j], exp[i, j]
        cells.append({"row": _plain(row_labels[i]), "col": _plain(col_labels[j]), "observed": int(o),
                      "expected": _f(e), "ratio": _f(o / e), "z": _f((o - e) / math.sqrt(e)),
                      "p": _f(_poisson_p(o, e))})
    for c, q in zip(cells, _bh([c["p"] for c in cells])):
        c["q"] = q
    flagged = sorted((c for c in cells if c["q"] < alpha), key=lambda c: -abs(c["z"]))
    skipped = int(obs.size - test.sum())
    notes = []
    if skipped:
        notes.append(f"{skipped} клітин з очікуваним < {min_expected:g} не перевірялися: замало подій для висновку.")
    if len(flagged) > top:
        notes.append(f"Показано {top} з {len(flagged)} відхилень із найбільшим |z|.")
    return {"cells": flagged[:top], "tested": len(cells), "skipped_small": skipped,
            "flagged": len(flagged), "notes": notes, **({} if keep is None else {"kept": flagged[:keep]})}


def trend(times, values) -> dict:
    """Монотонний тренд: Манн–Кендалл (kendalltau за часом) і нахил Тейла–Сена на одиницю часу.
    Пропуски (NaN) відкидаються: день без даних — не нуль."""
    t, v = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
    ok = np.isfinite(t) & np.isfinite(v)
    t, v = t[ok], v[ok]
    n = int(t.size)
    out = {"n": n, "tau": None, "p": None, "slope": None, "direction": "без тренду", "notes": []}
    if n >= 3:
        res = stats.kendalltau(t, v)
        out["tau"], out["p"] = _f(res.statistic), _f(res.pvalue)
        out["slope"] = _f(stats.theilslopes(v, t).slope)
        if out["p"] is not None and out["p"] < 0.05:
            out["direction"] = "зростає" if out["tau"] > 0 else "спадає"
    if n < 8:
        out["notes"].append(f"Лише {n} точок: тренд ненадійний.")
    return out


def trends(keys, times, values_2d, alpha=0.05) -> list[dict]:
    """Тренд для кожного рядка (ключа) з поправкою БГ на кількість рядків; напрям — за q."""
    res = [{"key": _plain(k), **trend(times, row)} for k, row in zip(keys, np.asarray(values_2d, dtype=float))]
    for r, q in zip(res, _bh([r["p"] for r in res])):
        r["q"] = q
        if q is None or q >= alpha:
            r["direction"] = "без тренду"
    return res
