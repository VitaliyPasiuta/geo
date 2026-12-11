import unittest

import numpy as np
from shapely.geometry import Point, box

from geo import tracks
from geo.ops import GEOD

T0 = np.datetime64("2026-01-01T00:00:00", "s")
ZONE = box(30.0, 49.99, 30.01, 50.01)
V = 0.00002  # град/с уздовж широти; межі зони перетинаються на t=500 і t=1000


def track(sec, lat=50.0, oid="a"):
    sec = np.asarray(sec, dtype=np.int64)
    return [oid] * len(sec), T0 + sec, 29.99 + V * sec, np.full(len(sec), lat)


def secs(iso):
    return (np.datetime64(iso, "s") - T0).astype(int)


class VisitsTest(unittest.TestCase):
    def check(self, v, enter, exit_, tol=3):
        self.assertAlmostEqual(secs(v["enter"]), enter, delta=tol)
        self.assertAlmostEqual(secs(v["exit"]), exit_, delta=tol)

    def test_sparse_crossing(self):
        r = tracks.visits(*track([0, 700, 1400, 2100]), ZONE)
        (v,) = r["visits"]
        self.check(v, 500, 1000)
        self.assertFalse(v["open_start"] or v["open_end"] or v["uncertain"])
        self.assertAlmostEqual(v["dwell_s"], 500, delta=5)
        self.assertEqual(r["objects"], 1)

    def test_pass_through(self):
        (v,) = tracks.visits(*track([0, 1400]), ZONE)["visits"]
        self.check(v, 500, 1000)

    def test_open_start_end(self):
        (v,) = tracks.visits(*track([700, 1400]), ZONE)["visits"]
        self.assertTrue(v["open_start"])
        self.check(v, 700, 1000)
        (v,) = tracks.visits(*track([0, 700]), ZONE)["visits"]
        self.assertTrue(v["open_end"])
        self.check(v, 500, 700)

    def test_big_gap_uncertain(self):
        r = tracks.visits(*track([0, 700, 1400]), ZONE, max_gap_s=600)
        (v,) = r["visits"]
        self.assertTrue(v["uncertain"])
        self.check(v, 700, 700, tol=0)
        self.assertTrue(r["notes"])
        r = tracks.visits(*track([0, 1400]), ZONE, max_gap_s=600)
        self.assertEqual(r["visits"], [])
        self.assertTrue(r["notes"])

    def test_unsorted_and_interleaved(self):
        a = track([0, 700, 1400, 2100])
        b = track([100, 800, 1500], lat=50.005, oid=7)
        cols = [np.concatenate([np.asarray(x, dtype=object if k == 0 else None), np.asarray(y, dtype=object if k == 0 else None)])
                for k, (x, y) in enumerate(zip(a, b))]
        cols[2][3] = np.nan  # рядок без координат відкидається
        o = np.random.default_rng(1).permutation(len(cols[0]))
        r = tracks.visits(*[c[o] for c in cols], ZONE)
        by = {v["id"]: v for v in r["visits"]}
        self.assertEqual(set(by), {"a", 7})
        self.check(by["a"], 500, 1000)
        self.check(by[7], 500, 1000)
        self.assertEqual(r["objects"], 2)
        self.assertTrue(any("відкинуто" in n for n in r["notes"]))

    def off_m(self, v, end, lon, lat=50.0):
        return GEOD.inv(v[end + "_lon"], v[end + "_lat"], lon, lat)[2]

    def test_crossing_points_on_boundary(self):
        for sec in ([0, 700, 1400, 2100], [0, 1400]):   # між відліками і наскрізь одним відрізком
            (v,) = tracks.visits(*track(sec), ZONE)["visits"]
            self.assertLess(self.off_m(v, "enter", 30.0), 1.0)
            self.assertLess(self.off_m(v, "exit", 30.01), 1.0)
            self.assertLess(ZONE.exterior.distance(Point(v["enter_lon"], v["enter_lat"])), 1e-5)

    def test_open_and_uncertain_ends_are_fixes(self):
        fix = 29.99 + V * 700
        (v,) = tracks.visits(*track([700, 1400]), ZONE)["visits"]
        self.assertEqual((v["enter_lon"], v["enter_lat"]), (round(fix, 6), 50.0))   # трек почався в зоні: сам відлік
        self.assertLess(self.off_m(v, "exit", 30.01), 1.0)
        (v,) = tracks.visits(*track([0, 700]), ZONE)["visits"]
        self.assertLess(self.off_m(v, "enter", 30.0), 1.0)
        self.assertEqual((v["exit_lon"], v["exit_lat"]), (round(fix, 6), 50.0))
        (v,) = tracks.visits(*track([0, 700, 1400]), ZONE, max_gap_s=600)["visits"]   # неточний перетин: теж відліки
        self.assertEqual((v["enter_lon"], v["exit_lon"]), (round(fix, 6), round(fix, 6)))


class StopsSpeedsTest(unittest.TestCase):
    def test_stops(self):
        rng = np.random.default_rng(0)
        sec, lon = [], []
        for s0, dur, x in [(0, 600, 30.0), (900, 120, 30.05), (1200, 0, 30.1)]:
            s = np.arange(s0, s0 + dur + 1, 30)
            sec.append(s)
            lon.append(x + rng.normal(0, 0.00005, len(s)))  # ~4 м шуму
        sec, lon = np.concatenate(sec), np.concatenate(lon)
        r = tracks.stops(["a"] * len(sec), T0 + sec, lon, np.full(len(sec), 50.0))
        (s,) = r
        self.assertEqual(s["duration_s"], 600)
        self.assertEqual(s["n"], 21)
        self.assertAlmostEqual(s["lon"], 30.0, places=4)

    def test_speeds_and_duplicates(self):
        ids, t, lon, lat = track(np.arange(0, 3001, 60))
        true = GEOD.inv(lon[0], lat[0], lon[-1], lat[-1])[2] / 3000
        ids, t, lon, lat = ids + ["a"], np.r_[t, t[5]], np.r_[lon, lon[5]], np.r_[lat, lat[5]]
        r = tracks.speeds(ids, t, lon, lat)
        (o,) = r["objects"]
        self.assertAlmostEqual(o["speed_median_mps"], true, delta=true * 1e-3)
        self.assertAlmostEqual(o["speed_p95_mps"], true, delta=true * 1e-3)
        self.assertAlmostEqual(o["distance_m"], true * 3000, delta=1)
        self.assertEqual(o["n"], 52)
        self.assertTrue(any("дублікати" in n for n in r["notes"]))

    def test_summary(self):
        ids, t, _, _ = track(np.arange(0, 601, 60))
        r = tracks.summary(ids + [5, 5], np.r_[t, T0, np.datetime64("NaT", "s")])
        self.assertEqual((r["objects"], r["rows"], r["median_interval_s"]), (2, 12, 60.0))
        self.assertEqual(r["time_range"], ["2026-01-01T00:00:00", "2026-01-01T00:10:00"])


E0 = int(T0.astype(np.int64))


class PathsTest(unittest.TestCase):
    # a: два проходи (6 і 3 відліки) і одинокий відлік; b — єдиний відлік
    SEC = np.r_[np.arange(0, 301, 60), np.arange(2000, 2121, 60), 5000]

    def data(self):
        ids, t, lon, lat = track(self.SEC)
        return ids + ["b"], np.r_[t, T0], np.r_[lon, 30.0], np.r_[lat, 50.0]

    def test_split_at_gaps(self):
        ids, t, lon, lat = self.data()
        o = np.random.default_rng(2).permutation(len(t))
        r = tracks.paths(np.asarray(ids, dtype=object)[o], t[o], lon[o], lat[o], max_gap_s=600)
        self.assertEqual([(x["id"], len(x["t"])) for x in r["runs"]], [("a", 6), ("a", 3)])   # одинокі відліки — не прохід
        first, second = r["runs"]
        self.assertEqual(first["t"].tolist(), (E0 + self.SEC[:6]).tolist())
        self.assertEqual(second["t"].tolist(), (E0 + self.SEC[6:9]).tolist())
        np.testing.assert_allclose(second["lon"], 29.99 + V * self.SEC[6:9])
        self.assertEqual(len(second["lat"]), 3)
        a, b = sorted(r["objects"], key=lambda x: x["id"])
        seg = GEOD.inv(lon[:-2][:-1], lat[:-2][:-1], lon[:-2][1:], lat[:-2][1:])[2]   # відрізки a за часом, без одинокого відліку
        self.assertAlmostEqual(a["distance_m"], seg[:5].sum() + seg[6:8].sum(), places=6)   # без відрізків через пропуски
        self.assertEqual((a["n"], a["duration_s"], a["start"], a["end"]), (10, 420.0, "2026-01-01T00:00:00", "2026-01-01T01:23:20"))
        self.assertEqual((b["n"], b["distance_m"], b["duration_s"], b["start"], b["end"]),
                         (1, 0.0, 0.0, "2026-01-01T00:00:00", "2026-01-01T00:00:00"))
        self.assertTrue(any(n.endswith(": 2") for n in r["notes"]), r["notes"])   # a@5000 і єдиний відлік b

    def test_no_gap_limit_and_empty(self):
        r = tracks.paths(*self.data())
        self.assertEqual([(x["id"], len(x["t"])) for x in r["runs"]], [("a", 10)])
        (a,) = [x for x in r["objects"] if x["id"] == "a"]
        self.assertEqual(a["duration_s"], 5000.0)
        self.assertEqual(tracks.paths([], np.array([], dtype="datetime64[s]"), [], []), {"objects": [], "runs": [], "notes": []})


class ThinTest(unittest.TestCase):
    @staticmethod
    def run_(oid, n, t0=0):
        return {"id": oid, "lon": np.linspace(30, 31, n), "lat": np.full(n, 50.0), "t": t0 + np.arange(n, dtype=float)}

    def test_object_cap_most_fixes_first(self):
        r = tracks.thin([self.run_("x", 5), self.run_("y", 4), self.run_("z", 7), self.run_("y", 5, t0=100)], 2, 1000)
        self.assertEqual([(x["id"], x["n"]) for x in r["runs"]], [("y", 4), ("z", 7), ("y", 5)])   # y: 9 відліків у двох проходах
        self.assertEqual((r["objects"], r["objects_total"], r["stride"], r["skipped"]), (2, 3, 1, 0))
        self.assertEqual(r["runs"][1]["t"].tolist(), list(range(7)))   # без проріджування вершини ті самі

    def test_vertex_cap_keeps_ends(self):
        runs = [self.run_("x", 101), self.run_("y", 11)]
        r = tracks.thin(runs, 10, 30)
        self.assertEqual(r["stride"], 4)   # крок 3 дав би 34 + 4 + 2 = 40 вершин, крок 4 — 25 + 3 + 2 = 30
        self.assertEqual(sum(len(x["t"]) for x in r["runs"]), 30)
        for src, x in zip(runs, r["runs"]):
            self.assertEqual((x["t"][0], x["t"][-1], x["n"]), (src["t"][0], src["t"][-1], len(src["t"])))
            self.assertEqual((x["lon"][0], x["lon"][-1]), (src["lon"][0], src["lon"][-1]))
            self.assertEqual(len(x["lon"]), len(x["t"]))
            self.assertEqual(len(x["lat"]), len(x["t"]))
        self.assertEqual(r["runs"][1]["t"].tolist(), [0, 4, 8, 10])

    def test_more_runs_than_vertices(self):
        r = tracks.thin([self.run_("x", n, t0=100 * n) for n in (2, 6, 3, 5, 4)], 10, 6)
        self.assertEqual([x["n"] for x in r["runs"]], [6, 5, 4])   # найдовші, у початковому порядку
        self.assertEqual((r["skipped"], r["stride"], [len(x["t"]) for x in r["runs"]]), (2, 5, [2, 2, 2]))
        self.assertEqual(tracks.thin([], 10, 6), {"runs": [], "objects": 0, "objects_total": 0, "stride": 1, "skipped": 0})


if __name__ == "__main__":
    unittest.main()
