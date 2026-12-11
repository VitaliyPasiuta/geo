"""geo_compare і geo_outliers на синтетичних наборах (Parquet через duckdb COPY, район не потрібен)."""
import json
import math
import shutil
import tempfile
import unittest

import duckdb
import numpy as np

from geo.service import GeoService

LON0, LAT0 = 37.0, 48.05
TMP = S = None


def xy(x, y):
    """Метри від початку сцени → [lon, lat] (локальна рівнокутна наближеність, досить для тестів)."""
    return [LON0 + x / (111_320 * math.cos(math.radians(LAT0))), LAT0 + y / 111_320]


def write(name, cols):
    """{колонка: масив} → Parquet; d — номер доби від 2026-01-05 (пн), стає колонкою часу ts."""
    con = duckdb.connect()
    con.register("t", {k: np.asarray(v) for k, v in cols.items()})
    ts = ", TIMESTAMP '2026-01-05 12:00:00' + to_days(cast(d as integer)) AS ts" if "d" in cols else ""
    path = f"{TMP}/{name}.parquet"
    con.execute(f"COPY (SELECT *{ts} FROM t) TO '{path}' (FORMAT parquet)")
    S.tables.load(path, name=name)


def poly(x0, y0, x1, y1):
    return ok("shape", kind="polygon", points=[xy(x0, y0), xy(x1, y0), xy(x1, y1), xy(x0, y1)])["id"]


def ok(tool, **params):
    out = S.call(tool, params)
    assert "error" not in out, (tool, params, out)
    return out


def setUpModule():
    global TMP, S
    TMP = tempfile.mkdtemp(prefix="geo-compare-")
    S = GeoService()
    rng = np.random.default_rng(1)
    # події в рамці 2000 × 1000 м: доби 0–9 по 10, 10–19 по 20 (удвічі), 20–24 по 10, 25–29 — без даних;
    # 80 % — у лівій половині; obj — 0…9 у перший період, 5…14 у другий
    d = np.repeat(np.arange(25), [10] * 10 + [20] * 10 + [10] * 5)
    i = np.arange(len(d))
    x = np.where(i % 5 == 0, 1000 + rng.random(len(d)) * 1000, rng.random(len(d)) * 1000)
    lon, lat = np.array([xy(a, b) for a, b in zip(x, rng.random(len(d)) * 1000)]).T
    write("ev", {"lon": lon, "lat": lat, "d": d, "obj": np.where(d < 10, i % 10, 5 + i % 10)})
    # рівна сітка 50 м без часу
    gx, gy = np.meshgrid(np.arange(25, 2000, 50), np.arange(25, 1000, 50))
    lon, lat = np.array([xy(a, b) for a, b in zip(gx.ravel(), gy.ravel())]).T
    write("grid", {"lon": lon, "lat": lat, "v": np.ones(len(lon))})
    # траса 5000 м, 10 ділянок × 28 діб: (5 + ділянка) × 2 у вихідні; сплеск +60 на ділянці 1500 у добу 10;
    # kind=1 — окремий ряд для тренду: ділянка 0 зростає (5 + доба), решта сталі
    rows = []
    for day in range(28):
        for b in range(10):
            n = (5 + b) * (2 if day % 7 in (5, 6) else 1) + (60 if (b, day) == (3, 10) else 0)
            rows += [(b, day, 0)] * n
        for b in range(5):
            rows += [(b, day, 1)] * (5 + day if b == 0 else 10)
    b, day, kind = np.array(rows).T
    lon, lat = np.array([xy(v * 500 + 250, 20) for v in b]).T
    write("route", {"lon": lon, "lat": lat, "d": day, "kind": kind})


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def small(out, limit=20_000):
    return len(json.dumps(out, ensure_ascii=False)) < limit


class Compare(unittest.TestCase):
    def test_periods_by_days_with_data(self):
        out = ok("compare", source="ev", groups=[{"name": "A", "time_from": "2026-01-05", "time_to": "2026-01-14"},
                                                 {"name": "B", "time_from": "2026-01-15", "time_to": "2026-01-24"},
                                                 {"name": "C", "time_from": "2026-01-25", "time_to": "2026-02-03"}])
        self.assertEqual(out["exposure"], "days")
        cov = {g["name"]: g["coverage"] for g in out["groups"]}
        self.assertEqual((cov["A"]["rows"], cov["A"]["days_with_data"]), (100, 10))
        self.assertEqual((cov["C"]["rows"], cov["C"]["days_with_data"]), (50, 5))   # календарних діб 10, з даними 5
        row = {r["group"]: r for r in out["rows"]}
        self.assertAlmostEqual(row["B"]["rate_ratio"], 2.0, places=6)
        self.assertLess(row["B"]["q"], 0.05)
        self.assertAlmostEqual(row["C"]["rate_ratio"], 1.0, places=6)   # пропуск у даних — не спад
        self.assertGreater(row["C"]["p"], 0.5)
        self.assertEqual(out["basis"]["time"], "ts")
        self.assertIsNone(out["basis"]["id"])
        self.assertTrue(small(out))

    def test_ids_not_seen(self):
        out = ok("compare", source="ev", id="obj", groups=[{"name": "A", "time_to": "2026-01-14"},
                                                          {"name": "B", "time_from": "2026-01-15", "time_to": "2026-01-24"}])
        ids = out["ids"][0]
        self.assertEqual((ids["group"], ids["new"], ids["not_seen"], ids["persisted"]), ("B", 5, 5, 5))
        self.assertEqual(sorted(ids["not_seen_sample"]), [0, 1, 2, 3, 4])
        self.assertTrue(any("не зафіксовані" in n for n in out["basis"]["notes"]))
        self.assertFalse(any("зник" in n and "не зниклі" not in n for n in out["basis"]["notes"]))

    def test_zones_by_area(self):
        half, whole = poly(0, 0, 1000, 1000), poly(0, 0, 2000, 1000)
        out = ok("compare", source="grid", groups=[{"name": "half", "within": half}, {"name": "whole", "within": whole}])
        self.assertEqual(out["exposure"], "area")
        r = out["rows"][0]
        self.assertEqual((r["ref_count"], r["count"]), (400, 800))
        self.assertAlmostEqual(r["rate_ratio"], 1.0, delta=0.03)
        self.assertIsNone(out["basis"]["time"])

    def test_events_vs_background(self):
        box, left, right = poly(0, 0, 2000, 1000), poly(0, 0, 1000, 1000), poly(1000, 0, 2000, 1000)
        out = ok("compare", source="ev", within=box, by=[{"key": "zone", "of": [left, right]}], reference="тло",
                 groups=[{"name": "тло", "background_step_m": 50}, {"name": "події"}])
        self.assertEqual(out["exposure"], "none")
        row = {r["key"]: r for r in out["rows"]}
        self.assertGreater(row[left]["share_ratio"], 1.4)
        self.assertLess(row[right]["share_ratio"], 0.6)
        self.assertLess(row[left]["q"], 0.05)
        self.assertEqual(out["keys"]["columns"], ["zone"])
        self.assertFalse([n for n in S.tables.names() if n.startswith("_bg_")])   # тимчасове тло прибрано
        self.assertTrue(small(out))

    def test_errors(self):
        no_time = S.call("compare", {"source": "grid", "groups": [{"name": "a", "time_to": "2026-01-10"}, {"name": "b"}]})
        self.assertEqual(no_time["code"], "bad_params")
        self.assertIn("часового", no_time["error"])
        self.assertEqual(S.call("compare", {"source": "nope", "groups": []})["code"], "not_found")
        self.assertEqual(S.call("compare", {"source": "ev", "groups": [{"name": "a"}]})["code"], "bad_params")


class Outliers(unittest.TestCase):
    def setUp(self):
        self.line = ok("shape", kind="line", points=[xy(0, 0), xy(5000, 0)])["id"]
        self.along = {"key": "along", "of": self.line, "step_m": 500, "max_offset_m": 200}

    def test_spike_found_rhythm_not(self):
        out = ok("outliers", source="route", rows=self.along, cols="time:day", where=[{"column": "kind", "op": "eq", "value": 0}])
        self.assertEqual(out["shape"], [10, 28])
        top = out["cells"][0]
        self.assertEqual((top["row"], top["col"][:10]), (1500, "2026-01-15"))
        self.assertGreater(top["ratio"], 3)
        # вихідні вдвічі жвавіші й ділянки різні, але це рядок × стовпець — не відхилення
        self.assertTrue(all(c["row"] == 1500 or c["col"][:10] == "2026-01-15" for c in out["cells"]), out["cells"])
        self.assertTrue(small(out))

    def test_trend(self):
        out = ok("outliers", source="route", rows=self.along, cols="time:day", trend=True,
                 where=[{"column": "kind", "op": "eq", "value": 1}])
        self.assertEqual(out["trends_tested"], 5)
        self.assertEqual([(t["key"], t["direction"]) for t in out["trends"]], [(0, "зростає")])
        self.assertEqual(S.call("outliers", {"source": "route", "rows": self.along, "cols": "kind", "trend": True})["code"], "bad_params")


if __name__ == "__main__":
    unittest.main()
