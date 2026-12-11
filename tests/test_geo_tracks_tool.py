"""Інструмент tracks через GeoService: перевірка параметрів, visits / stops / speeds / paths / summary, показ на карті."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import duckdb
import numpy as np

from geo import service
from geo.service import GeoService

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T0 = np.datetime64("2026-01-01T00:00:00", "s")
E0 = int(T0.astype(np.int64))


def secs(iso):
    return int((np.datetime64(iso, "s") - T0).astype(int))


class TracksTool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.chdir(ROOT)
        cls.tmp = tempfile.mkdtemp()
        cls.env = mock.patch.dict(os.environ, {"GEO_LOAD_DIR": cls.tmp})
        cls.env.start()
        # a, b рухаються на схід зі швидкістю 0.00002°/с і перетинають зону (lon 30.0…30.01): a — на t=500 і t=1000;
        # c стоїть на місці поза зоною 1500 с
        rows = ([("a", s, 29.99 + 0.00002 * s, 50.0) for s in (0, 700, 1400, 2100)]
                + [("b", s, 29.99 + 0.00002 * s, 50.005) for s in (100, 800, 1500)]
                + [("c", s, 30.05, 50.0) for s in range(0, 1501, 300)])
        values = ", ".join(f"('{o}', {s}, {x}, {y})" for o, s, x, y in rows)
        con = duckdb.connect()
        con.execute(f"""COPY (SELECT oid, TIMESTAMP '2026-01-01 00:00:00' + to_seconds(s) AS ts, lon, lat
                             FROM (VALUES {values}) v(oid, s, lon, lat)) TO '{cls.tmp}/trk.parquet' (FORMAT parquet)""")
        con.execute(f"COPY (SELECT oid, lon, lat FROM (VALUES {values}) v(oid, s, lon, lat)) TO '{cls.tmp}/notime.parquet' (FORMAT parquet)")
        # many: 250 об'єктів із числовим id; об'єкт o має 400 − o відліків щохвилини
        con.execute(f"""COPY (SELECT o AS oid, TIMESTAMP '2026-01-01 00:00:00' + to_seconds(s * 60) AS ts,
                                    30 + o * 0.001 AS lon, 50 + s * 0.0001 AS lat
                             FROM range(250) a(o), range(400) b(s) WHERE s < 400 - o) TO '{cls.tmp}/many.parquet' (FORMAT parquet)""")
        cls.svc = GeoService()
        assert "error" not in cls.svc.call("load", {"path": "many.parquet", "name": "many"})
        assert "error" not in cls.svc.call("load", {"path": "trk.parquet", "name": "trk"})
        assert "error" not in cls.svc.call("load", {"path": "notime.parquet", "name": "notime"})
        cls.zone = cls.svc.call("shape", {"kind": "polygon", "points": [[30.0, 49.99], [30.01, 49.99], [30.01, 50.01], [30.0, 50.01]]})["id"]

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def ok(self, **p):
        out = self.svc.call("tracks", {"source": "trk", **p})
        self.assertNotIn("error", out, out)
        return out

    def test_visits_interpolated(self):
        r = self.ok(op="visits", id="oid", within=self.zone)
        self.assertEqual([v["id"] for v in r["visits"]], ["a", "b"])   # за часом входу
        a, b = r["visits"]
        self.assertAlmostEqual(secs(a["enter"]), 500, delta=3)
        self.assertAlmostEqual(secs(a["exit"]), 1000, delta=3)
        self.assertAlmostEqual(secs(b["enter"]), 500, delta=3)
        self.assertEqual((r["total"], r["truncated"], r["objects"]), (2, False, 2))
        self.assertEqual(r["basis"]["rows"], 13)   # рядки поза зоною не відкинуто: вони потрібні для інтерполяції
        self.assertEqual(r["basis"]["time"], "ts")

    def test_missing_id_lists_candidates(self):
        r = self.svc.call("tracks", {"source": "trk", "op": "visits", "within": self.zone})
        self.assertEqual(r["code"], "bad_params")
        self.assertIn("oid", r["error"])

    def test_no_time_column(self):
        r = self.svc.call("tracks", {"source": "notime", "id": "oid"})
        self.assertEqual(r["code"], "bad_params")
        self.assertIn("часу", r["error"])

    def test_stops_and_speeds(self):
        r = self.ok(op="stops", id="oid", radius_m=20, min_duration_s=600)
        self.assertEqual([(s["id"], s["duration_s"]) for s in r["stops"]], [("c", 1500.0)])
        r = self.ok(op="speeds", id="oid")
        self.assertEqual([s["id"] for s in r["speeds"]], ["a", "b", "c"])   # за відстанню
        self.assertAlmostEqual(r["speeds"][0]["distance_m"] / 2100, 0.00002 * 111_320 * np.cos(np.radians(50)), delta=0.05)

    def test_limit_truncated(self):
        r = self.ok(op="speeds", id="oid", limit=1)
        self.assertEqual((len(r["speeds"]), r["total"], r["truncated"]), (1, 3, True))

    def test_summary_and_within_filter(self):
        r = self.ok(op="summary", id="oid")
        self.assertEqual((r["objects"], r["rows"]), (3, 13))
        self.assertEqual(r["basis"]["notes"], [])
        r = self.ok(op="summary", id="oid", within=self.zone)
        self.assertEqual(r["rows"], 2)   # для summary within відбирає рядки: лише відліки a@700 і b@800
        self.assertTrue(any("не треки" in n for n in r["basis"]["notes"]), r)   # по одному відліку на об'єкт

    def test_error_codes(self):
        self.assertEqual(self.svc.call("tracks", {"source": "trk", "op": "visits", "id": "oid"})["code"], "bad_params")
        self.assertEqual(self.svc.call("tracks", {"source": "trk", "op": "jumps", "id": "oid"})["code"], "bad_params")
        self.assertEqual(self.svc.call("tracks", {"source": "trk", "bogus": 1})["code"], "bad_params")
        self.assertEqual(self.svc.call("tracks", {"source": "nope", "id": "oid"})["code"], "not_found")
        gap = self.svc.call("tracks", {"source": "trk", "op": "paths", "id": "oid", "max_gap_s": "довго"})
        self.assertEqual(gap.get("code"), "bad_params", gap)
        self.assertIn("max_gap_s", gap["error"])
        self.assertEqual(self.svc.call("tracks", {"source": "trk", "id": "oid", "tz": "Nowhere/City"})["code"], "bad_params")

    def test_bounds_are_read_in_tz(self):
        # 02:00–02:25 за Києвом узимку = 00:00–00:25 UTC: відліки до 1500 с включно; час у відповіді лишається UTC
        f = dict(time_from="2026-01-01T02:00:00", time_to="2026-01-01T02:25:00", tz="Europe/Kyiv")
        r = self.ok(op="summary", id="oid", **f)
        self.assertEqual((r["rows"], r["time_range"]), (12, ["2026-01-01T00:00:00", "2026-01-01T00:25:00"]))
        self.assertEqual(self.ok(op="summary", id="oid", time_from=f["time_from"], time_to=f["time_to"])["rows"], 0)
        _, v, _ = self.shown(op="paths", id="oid", **f)
        e0 = int(T0.astype("datetime64[s]").astype(int))   # вікно відображення — секунди епохи UTC, [from, to)
        self.assertEqual((v["time"]["tz"], v["time"]["from"], round(v["time"]["to"] * 10 ** 6)), ("Europe/Kyiv", e0, (e0 + 1500) * 10 ** 6 + 1))

    def test_paths(self):
        r = self.ok(op="paths", id="oid")
        self.assertEqual([p["id"] for p in r["paths"]], ["a", "b", "c"])   # за шляхом
        a = r["paths"][0]
        self.assertEqual((a["n"], a["duration_s"], a["start"], a["end"]), (4, 2100.0, "2026-01-01T00:00:00", "2026-01-01T00:35:00"))
        self.assertAlmostEqual(a["distance_m"] / 2100, 0.00002 * 111_320 * np.cos(np.radians(50)), delta=0.05)
        self.assertEqual((r["total"], r["objects"], r["truncated"], r["basis"]["max_gap_s"]), (3, 3, False, 5000.0))
        self.assertNotIn("view", r)   # без show відображення не створюється
        r = self.ok(op="paths", id="oid", max_gap_s=600)   # у a і b між відліками 700 с — жодного проходу
        self.assertEqual({p["id"]: p["duration_s"] for p in r["paths"]}, {"a": 0.0, "b": 0.0, "c": 1500.0})
        self.assertTrue(any(n.endswith(": 7") for n in r["basis"]["notes"]), r["basis"])

    def shown(self, **p):
        """Відповідь інструмента і тіло відображення, яке віддає сервіс; заодно — що воно зареєстроване на сцені."""
        r = self.ok(show=True, **p)
        v = r["view"]
        self.assertEqual(v["url"], f"/api/geo/view/{v['id']}.geojson")
        self.assertIn(v["id"], [x["id"] for x in self.svc.scene()["views"]])
        stored = self.svc.view(v["id"])
        self.assertEqual(stored["media"], "application/geo+json")
        self.assertEqual({k: stored["recipe"][k] for k in ("name", "where", "time_from", "time_to", "tz")},
                         {"name": p.get("source", "trk"), "where": p.get("where"), "time_from": p.get("time_from"),
                          "time_to": p.get("time_to"), "tz": p.get("tz", "UTC")})
        self.assertEqual(stored["recipe"]["zone"] is None, p.get("within") is None)
        body = json.loads(stored["body"])
        self.assertEqual(body["type"], "FeatureCollection")
        return r, v, body

    def meta(self, v, **want):
        self.assertEqual({k: v[k] for k in want}, want)

    def test_show_paths(self):
        r, v, body = self.shown(op="paths", id="oid")
        self.meta(v, dataset="trk", mode="tracks", n=13, objects=3, objects_total=3, decimated=1, id_column="oid",
                  bounds=[29.99, 50.0, 30.05, 50.005], title="trk: треки")
        self.assertEqual({k: body[k] for k in body if k not in ("type", "features")}, {"objects": 3, "objects_total": 3, "decimated": 1})
        a, b, c = body["features"]
        t = [E0, E0 + 700, E0 + 1400, E0 + 2100]
        self.assertEqual(a, {"type": "Feature", "properties": {"id": "a", "t": t, "t0": t[0], "t1": t[-1], "n": 4},
                             "geometry": {"type": "LineString", "coordinates": [[29.99, 50.0], [30.004, 50.0], [30.018, 50.0], [30.032, 50.0]]}})
        self.assertTrue(all(type(x) is int for x in a["properties"]["t"] + [a["properties"]["t0"], a["properties"]["t1"]]))
        self.assertEqual([(f["properties"]["id"], f["properties"]["n"], len(f["geometry"]["coordinates"])) for f in (b, c)],
                         [("b", 3, 3), ("c", 6, 6)])
        self.assertEqual(len(r["paths"]), 3)   # сама відповідь та сама, що й без show

    def test_show_paths_caps(self):
        r, v, body = self.shown(source="many", op="paths", id="oid")
        self.assertEqual((service.TRACK_VIEW_OBJECTS, service.TRACK_VIEW_VERTICES), (200, 50_000))
        self.assertEqual((r["objects"], r["total"], len(r["paths"])), (250, 250, 50))
        feats = body["features"]
        self.assertEqual({f["properties"]["id"] for f in feats}, {str(o) for o in range(200)})   # найбільше відліків; id — рядок
        n = sum(len(f["properties"]["t"]) for f in feats)
        self.assertLessEqual(n, 50_000)   # без проріджування було б 60 100
        self.meta(v, mode="tracks", n=n, objects=200, objects_total=250, decimated=2)
        self.assertEqual((body["objects"], body["objects_total"], body["decimated"]), (200, 250, 2))
        for f in feats:
            p, o = f["properties"], int(f["properties"]["id"])
            last = E0 + (400 - o - 1) * 60
            self.assertEqual((p["t"][0], p["t"][1], p["t"][-1], p["t0"], p["t1"], p["n"]), (E0, E0 + 120, last, E0, last, 400 - o))
            self.assertEqual(len(p["t"]), len(f["geometry"]["coordinates"]))
            self.assertEqual(f["geometry"]["coordinates"][-1], [round(30 + o * 0.001, 6), round(50 + (400 - o - 1) * 0.0001, 6)])
        self.assertTrue(all(c == [round(c[0], 6), round(c[1], 6)] for f in feats for c in f["geometry"]["coordinates"]))

    def test_show_paths_run_cap(self):
        with mock.patch.object(service, "TRACK_VIEW_VERTICES", 4):   # три проходи по два кінці не вміщаються
            r, v, body = self.shown(op="paths", id="oid")
        self.assertEqual([(f["properties"]["id"], f["properties"]["n"], len(f["properties"]["t"])) for f in body["features"]],
                         [("a", 4, 2), ("c", 6, 2)])
        self.meta(v, n=4, objects=2, objects_total=3, decimated=5)
        self.assertTrue(any("проходів забагато" in n for n in r["basis"]["notes"]), r["basis"])

    def test_show_stops(self):
        r, v, body = self.shown(op="stops", id="oid", radius_m=20, min_duration_s=600)
        self.meta(v, dataset="trk", mode="stops", n=1, total=1, max=1500.0, id_column="oid", bounds=[30.05, 50.0, 30.05, 50.0],
                  title="trk: зупинки")
        self.assertEqual(body, {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"id": "c", "t": E0, "t1": E0 + 1500, "duration_s": 1500.0, "n": 6},
             "geometry": {"type": "Point", "coordinates": [30.05, 50.0]}}]})
        self.assertTrue(all(type(body["features"][0]["properties"][k]) is int for k in ("t", "t1", "n")))

    def test_show_stops_all_not_only_limit(self):
        with mock.patch.object(service, "AUTO_POINTS_MAX", 150):
            # крок між відліками ≈ 11 м: у радіусі 30 м — по три відліки (120 с), наприкінці треку — коротші
            r, v, body = self.shown(source="many", op="stops", id="oid", radius_m=30, min_duration_s=0, limit=3)
        self.assertEqual((len(r["stops"]), r["total"] > 20_000), (3, True))   # у відповідь — limit, на карту — усі до ліміту показу
        self.meta(v, mode="stops", n=150, total=r["total"], max=120.0)
        self.assertEqual([f["properties"]["duration_s"] for f in body["features"]], [120.0] * 150)   # лишаються найдовші

    def test_show_visits(self):
        r, v, body = self.shown(op="visits", id="oid", within=self.zone)
        self.meta(v, dataset="trk", mode="visits", n=2, total=2, within=self.zone, id_column="oid", title="trk: візити")
        feats = sorted(body["features"], key=lambda f: (f["properties"]["id"], f["properties"]["kind"]))   # у тілі — за тривалістю
        self.assertEqual([(f["properties"]["id"], f["properties"]["kind"]) for f in feats],
                         [("a", "enter"), ("a", "exit"), ("b", "enter"), ("b", "exit")])
        for f, (lon, lat, s) in zip(feats, [(30.0, 50.0, 500), (30.01, 50.0, 1000), (30.0, 50.005, 500), (30.01, 50.005, 1000)]):
            p, (x, y) = f["properties"], f["geometry"]["coordinates"]
            self.assertEqual(set(p), {"id", "t", "kind", "dwell_s", "open", "uncertain"})
            self.assertEqual((f["geometry"]["type"], type(p["t"]), p["open"], p["uncertain"]), ("Point", int, False, False))
            self.assertAlmostEqual(p["t"], E0 + s, delta=3)
            self.assertAlmostEqual(p["dwell_s"], 500, delta=5)
            self.assertAlmostEqual(x, lon, delta=1e-5)   # ≈ 0,7 м: на межі зони
            self.assertAlmostEqual(y, lat, delta=1e-5)
            self.assertEqual((x, y), (round(x, 6), round(y, 6)))
        self.assertEqual([round(b, 4) for b in v["bounds"]], [30.0, 50.0, 30.01, 50.005])
        a = r["visits"][0]
        self.assertEqual([a["enter_lon"], a["enter_lat"]], feats[0]["geometry"]["coordinates"])

    def test_show_open_visit(self):
        # з 00:11 трек a починається вже в зоні (відлік на 700 с): вхід — сам відлік і край даних, а не перетин межі
        r, v, body = self.shown(op="visits", id="oid", within=self.zone, where=[{"column": "oid", "op": "eq", "value": "a"}],
                                time_from="2026-01-01T00:11:00")
        enter, exit_ = body["features"]
        self.assertEqual((enter["properties"]["open"], enter["properties"]["t"], enter["geometry"]["coordinates"]),
                         (True, E0 + 700, [30.004, 50.0]))
        self.assertEqual((exit_["properties"]["open"], exit_["properties"]["kind"]), (False, "exit"))
        self.assertTrue(r["visits"][0]["open_start"])

    def test_show_nothing_to_draw(self):
        before = [x["id"] for x in self.svc.scene()["views"]]
        for p in (dict(op="stops", min_duration_s=1e6), dict(op="paths", max_gap_s=1),
                  dict(op="visits", within=self.zone, where=[{"column": "oid", "op": "eq", "value": "c"}])):
            r = self.ok(id="oid", show=True, **p)
            self.assertIsNone(r["view"], p)
            self.assertTrue(any("на карту нічого не покладено" in n for n in r["basis"]["notes"]), r["basis"])
        self.assertEqual([x["id"] for x in self.svc.scene()["views"]], before)

    def test_show_needs_drawable_op(self):
        for op in ("summary", "speeds"):
            r = self.svc.call("tracks", {"source": "trk", "op": op, "id": "oid", "show": True})
            self.assertEqual(r["code"], "bad_params")
            for name in ("paths", "stops", "visits"):
                self.assertIn(name, r["error"])


if __name__ == "__main__":
    unittest.main()
