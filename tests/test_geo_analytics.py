"""Просторові ключі в aggregate / export / show, тло, підсумок обрізаної таблиці, файли сеансів."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import duckdb
import numpy as np
import shapely
from pyproj import Geod
from shapely.geometry import Polygon

from geo.service import GeoService
from tests.region_fixture import build_region

N = 3000
LINE = [[37.01, 48.02], [37.04, 48.02]]          # ≈ 2236 м на схід
STEP, OFF = 500, 200
WEST = [[37.0, 48.01], [37.025, 48.01], [37.025, 48.03], [37.0, 48.03]]
EAST = [[37.025, 48.01], [37.05, 48.01], [37.05, 48.03], [37.025, 48.03]]
TMP = ENV = None


def setUpModule():
    global TMP, ENV
    TMP = tempfile.mkdtemp(prefix="geo-analytics-")
    ENV = mock.patch.dict(os.environ, {"GEO_LOAD_DIR": TMP})
    ENV.start()


def tearDownModule():
    ENV.stop()
    shutil.rmtree(TMP, ignore_errors=True)


def ok(svc, tool, session="", **params):
    out = svc.call(tool, params, session=session)
    assert "error" not in out, (tool, params, out)
    return out


def points_file(name, lon, lat, days=30):
    con = duckdb.connect()
    con.register("src", {"lon": lon, "lat": lat, "d": np.arange(len(lon)) % days, "q": np.arange(len(lon)) % 7 * 1.0})
    path = os.path.join(TMP, name)
    con.execute(f"copy (select lon, lat, timestamp '2026-08-01 12:00' + to_days(cast(d as integer)) as t, q from src) "
                f"to '{path}' (format parquet)")
    return path


class Keys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.lon, cls.lat = rng.uniform(37.005, 37.045, N), rng.uniform(48.015, 48.025, N)
        points_file("pts.parquet", cls.lon, cls.lat)
        cls.svc = GeoService()
        ok(cls.svc, "load", path="pts.parquet", name="pts")
        cls.ln = ok(cls.svc, "shape", kind="line", points=LINE)["id"]
        cls.west = ok(cls.svc, "shape", kind="polygon", points=WEST)["id"]
        cls.east = ok(cls.svc, "shape", kind="polygon", points=EAST)["id"]
        cls.along = {"key": "along", "of": cls.ln, "step_m": STEP, "max_offset_m": OFF}
        cls.lab = f"along:{cls.ln}:{STEP}"

    def corridor(self):
        """Незалежна оцінка: точки в прямокутнику коридору (траса — пряма вздовж широти)."""
        geod = Geod(ellps="WGS84")
        _, _, dy = geod.inv(self.lon, self.lat, self.lon, np.full(N, 48.02))
        return (dy <= OFF) & (self.lon >= LINE[0][0]) & (self.lon <= LINE[1][0])

    def test_bad_inputs_are_param_errors(self):
        call = lambda **p: self.svc.call("aggregate", p)   # noqa: E731
        two = [{"key": "zone", "of": [self.west]}, {"key": "zone", "of": [self.east]}]
        self.assertEqual(call(source="pts", by=two)["code"], "bad_params")               # однакова назва — не мовчазна підміна
        self.assertEqual(call(source="pts", by=[{**self.along, "step_m": 0.5}])["code"], "bad_params")   # тисячі ділянок
        r = call(source="background", within=self.west, by=[{"key": "zone", "of": [self.west]}], background_step_m=None)
        self.assertEqual(r["background_step_m"], 50.0)                                   # None — типовий крок
        self.assertEqual(call(source="background", within=self.west, by=["zone"], background_step_m=[1])["code"], "bad_params")
        thin = ok(self.svc, "derive", op="buffer", of=ok(self.svc, "shape", kind="line", points=[[37.0, 48.0], [37.4, 48.3]])["id"],
                  distance_m=2)["id"]
        self.assertEqual(call(source="background", within=thin, by=[{"key": "zone", "of": [thin]}], background_step_m=1)["code"],
                         "bad_params")                                                   # рамка косої смуги — мільярди клітин

    def test_along_summary_per_km(self):
        r = ok(self.svc, "aggregate", source="pts", by=[self.along, "time:day"], limit=10)
        self.assertTrue(r["truncated"])
        self.assertEqual(len(r["rows"]), 10)
        self.assertAlmostEqual(r["count"], int(self.corridor().sum()), delta=N * 0.01)
        m = r["keys"][self.lab]
        self.assertEqual(m["n_bins"], 5)
        self.assertAlmostEqual(m["length_m"], 2236, delta=15)
        s = r["summary"][self.lab]
        self.assertEqual(s["columns"], [self.lab, "value", "length_m", "per_km"])
        self.assertEqual(len(s["rows"]), 5)
        self.assertEqual(sum(row[1] for row in s["rows"]), r["count"])
        for start, v, length, per_km in s["rows"]:
            self.assertAlmostEqual(per_km, v / length * 1000, delta=0.01)
        last = next(row for row in s["rows"] if row[0] == 2000)
        self.assertAlmostEqual(last[2], m["length_m"] - 2000, delta=0.2)
        # щільність на останній неповній ділянці — того ж порядку, що на повних
        full = [row[3] for row in s["rows"] if row[0] < 2000]
        self.assertAlmostEqual(last[3], np.mean(full), delta=np.mean(full) * 0.3)
        days = r["summary"]["time:day"]
        self.assertEqual(days["total_groups"], 30)
        self.assertEqual(len(days["rows"]), 20)

    def test_not_truncated_has_no_summary(self):
        r = ok(self.svc, "aggregate", source="pts", by=[self.along], limit=50)
        self.assertFalse(r["truncated"])
        self.assertNotIn("summary", r)

    def test_zone_key(self):
        r = ok(self.svc, "aggregate", source="pts", by=[{"key": "zone", "of": [self.west, self.east]}])
        got = dict(r["rows"])
        lon, lat = self.lon, self.lat
        inside = (lat > 48.01) & (lat < 48.03)
        self.assertEqual(got[self.west], int((inside & (lon < 37.025)).sum()))
        self.assertEqual(got[self.east], int((inside & (lon > 37.025)).sum()))
        self.assertEqual(set(r["keys"]["zone"]["area_km2"]), {self.west, self.east})

    def test_dist_to_scene_object(self):
        pt = ok(self.svc, "shape", kind="point", points=[[37.025, 48.02]])["id"]
        r = ok(self.svc, "aggregate", source="pts", by=[{"key": "dist", "of": pt, "bins_m": [300, 1000]}])
        got = dict(r["rows"])
        _, _, d = Geod(ellps="WGS84").inv(self.lon, self.lat, np.full(N, 37.025), np.full(N, 48.02))
        exp = {"0–300": (d <= 300).sum(), "300–1000": ((d > 300) & (d <= 1000)).sum(), ">1000": (d > 1000).sum()}
        for k, v in exp.items():
            self.assertAlmostEqual(got.get(k, 0), int(v), delta=3)

    def test_background_shares(self):
        both = ok(self.svc, "shape", kind="polygon", points=[[37.0, 48.01], [37.05, 48.01], [37.05, 48.03], [37.0, 48.03]])["id"]
        # західна зона — чверть загальної за площею
        q = ok(self.svc, "shape", kind="polygon", points=[[37.0, 48.01], [37.0125, 48.01], [37.0125, 48.03], [37.0, 48.03]])["id"]
        r = ok(self.svc, "aggregate", source="background", within=both, background_step_m=50, by=[{"key": "zone", "of": [q, both]}])
        got = dict(r["rows"])
        self.assertAlmostEqual(got[q] / r["count"], 0.25, delta=0.02)
        self.assertEqual(r["background_step_m"], 50)
        self.assertEqual(self.svc.tables.names(), [n for n in self.svc.tables.names() if not n.startswith("_bg")])
        self.assertNotIn("background", json.dumps(ok(self.svc, "describe", target="scene")))
        # без полігону — зрозуміла помилка
        self.assertIn("within", self.svc.call("aggregate", {"source": "background", "by": ["time:day"]})["error"])
        self.assertIn("не полігон", self.svc.call("aggregate", {"source": "background", "within": self.ln, "by": []})["error"])

    def test_show_along(self):
        v = ok(self.svc, "show", targets="pts", along=self.along)["views"][0]
        self.assertEqual((v["mode"], v["cell_m"]), ("grid", STEP))
        body = json.loads(self.svc.views[v["id"]]["body"])
        feats = body["features"]
        self.assertEqual(len(feats), 5)
        self.assertTrue(all(f["geometry"]["type"] == "Polygon" for f in feats))
        total = ok(self.svc, "aggregate", source="pts", by=[self.along])["count"]
        self.assertEqual(sum(f["properties"]["count"] for f in feats), total)
        p = feats[0]["properties"]
        self.assertAlmostEqual(p["value"], p["count"] / STEP * 1000, delta=0.01)
        self.assertEqual(self.svc.call("show", {"targets": "pts", "along": self.along, "mode": "points"})["code"], "bad_params")


class SessionFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(5)
        points_file("pts2.parquet", rng.uniform(37.005, 37.045, 500), rng.uniform(48.015, 48.025, 500))
        cls.svc = GeoService()
        ok(cls.svc, "load", path="pts2.parquet", name="pts2")
        cls.ln = ok(cls.svc, "shape", session="s1", kind="line", points=LINE)["id"]
        cls.along = {"key": "along", "of": cls.ln, "step_m": STEP, "max_offset_m": OFF}

    def test_aggregate_path_in_session_folder(self):
        r = ok(self.svc, "aggregate", session="s1", source="pts2", by=[self.along, "time:day"], limit=5, path="agg/a.parquet")
        self.assertEqual(r["path"], "agg/a.parquet")
        f = os.path.join(TMP, ".sessions", "s1", "agg", "a.parquet")
        self.assertTrue(os.path.isfile(f))
        self.assertFalse(os.path.exists(os.path.join(TMP, "agg", "a.parquet")))
        n, rows = duckdb.sql(f"select count(*), sum(rows) from '{f}'").fetchone()
        self.assertEqual((n, rows), (r["total_groups"], r["count"]))

    def test_export_source_and_isolation(self):
        lab = f"along:{self.ln}:{STEP}"
        r = ok(self.svc, "export", session="s1", source="pts2", by=[self.along], path="rows.csv")
        self.assertEqual(r["path"], "rows.csv")
        self.assertEqual(r["columns"], ["lon", "lat", "t", "q", lab])
        cnt = ok(self.svc, "aggregate", session="s1", source="pts2", by=[self.along])["count"]
        self.assertEqual(r["rows"], cnt)
        f = os.path.join(TMP, ".sessions", "s1", "rows.csv")
        self.assertEqual(duckdb.sql(f"select count(*), count(\"{lab}\") from read_csv('{f}')").fetchone(), (cnt, cnt))
        some = ok(self.svc, "export", session="s1", source="pts2", columns=["q"], path="q.parquet")
        self.assertEqual((some["columns"], some["rows"]), (["q"], 500))
        # свій файл читається тим самим відносним шляхом, чужий — ні
        self.assertEqual(ok(self.svc, "load", session="s1", path="rows.csv", name="mine")["rows"], cnt)
        other = self.svc.call("load", {"path": ".sessions/s1/rows.csv"}, session="s2")
        self.assertEqual(other["code"], "bad_params")
        self.assertEqual(self.svc.call("load", {"path": "rows.csv"}, session="s2")["code"], "not_found")
        self.assertEqual(self.svc.call("load", {"path": ".sessions/s1/rows.csv"})["code"], "bad_params")
        self.assertEqual(self.svc.call("export", {"source": "pts2", "path": "../s2/x.csv"}, session="s1")["code"], "bad_params")
        # те саме для GeoJSON
        ok(self.svc, "export", session="s1", targets=[self.ln], path="ln.geojson")
        self.assertTrue(os.path.isfile(os.path.join(TMP, ".sessions", "s1", "ln.geojson")))
        self.assertEqual(ok(self.svc, "add", session="s1", path="ln.geojson")["count"], 1)
        self.assertEqual(self.svc.call("add", {"path": ".sessions/s1/ln.geojson"}, session="s2")["code"], "bad_params")
        self.assertEqual(self.svc.call("export", {"targets": [self.ln], "source": "pts2", "path": "x.csv"}, session="s1")["code"], "bad_params")
        self.assertEqual(self.svc.call("export", {"source": "pts2"}, session="s1")["code"], "bad_params")


class RegionKeys(unittest.TestCase):
    def test_terrain_and_layer_dist(self):
        tmp = tempfile.mkdtemp(prefix="geo-analytics-reg-")
        try:
            with mock.patch.dict(os.environ, {"GEO_REGION_DIR": build_region(os.path.join(tmp, "reg"))}):
                rng = np.random.default_rng(9)
                lon = np.r_[37.03 + rng.uniform(-0.001, 0.001, 100), 37.08 + rng.uniform(-0.001, 0.001, 60)]
                lat = 48.07 + rng.uniform(-0.001, 0.001, 160)
                points_file("reg.parquet", lon, lat)
                svc = GeoService()
                ok(svc, "load", path="reg.parquet", name="reg")
                r = ok(svc, "aggregate", source="reg", by=[{"key": "terrain", "of": "cover"}, {"key": "dist", "of": "roads", "bins_m": [500, 1000, 2000]}])
                self.assertEqual(sorted(map(tuple, r["rows"]), key=lambda x: x[0]), [("ліс", "1000–2000", 100), ("рілля", ">2000", 60)])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
