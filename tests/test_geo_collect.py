"""geo_collect (список / пошук → один об'єкт) і geo_pick (обрати частини мультиоб'єкта) на синтетичному районі."""
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

from geo.service import GeoService
from tests.region_fixture import BBOX, PEAK, build_region

TMP = ENV = S = ZONE = None
BRIDGE = [{"column": "bridge", "op": "eq", "value": "yes"}]


def setUpModule():
    global TMP, ENV, S, ZONE
    TMP = tempfile.mkdtemp(prefix="geo-b2-collect-")
    ENV = mock.patch.dict(os.environ, {"GEO_REGION_DIR": build_region(os.path.join(TMP, "reg"))})
    ENV.start()
    S = GeoService()
    ZONE = ok("shape", kind="polygon", points=[[BBOX[0], BBOX[1]], [BBOX[2], BBOX[1]], [BBOX[2], BBOX[3]], [BBOX[0], BBOX[3]]])["id"]


def tearDownModule():
    ENV.stop()
    shutil.rmtree(TMP, ignore_errors=True)


def ok(tool, **params):
    out = S.call(tool, params)
    assert "error" not in out, (tool, params, out)
    return out


def geom(ref):
    return S._geom(ref)


class Collect(unittest.TestCase):
    def test_bridges(self):
        c = ok("collect", source="roads", within=ZONE, where=BRIDGE)
        self.assertEqual((c["type"], c["count"], c["parts"]), ("MultiLineString", 1, 1))
        self.assertAlmostEqual(geom(c["id"]).length, 0.004, places=6)       # лінія як є, без буфера

    def test_refs_from_find(self):
        f = ok("find", source="roads", within=ZONE)
        c = ok("collect", refs=[it["ref"] for it in f["items"]], name="дороги")
        self.assertEqual((c["type"], c["count"], c["parts"]), ("MultiLineString", 4, 4))
        lines = ok("collect", source="roads", near=[37.05, 48.03], radius_m=500)
        self.assertEqual(lines["count"], 3)

    def test_empty_mixed_and_args(self):
        self.assertEqual(ok("collect", source="roads", within=ZONE, where=[{"column": "bridge", "op": "eq", "value": "no"}]),
                         {"empty": True, "count": 0})
        pt = ok("shape", kind="point", points=[[37.03, 48.03]])["id"]
        err = S.call("collect", {"refs": [pt, "roads:0"]})["error"]
        self.assertIn("окремо", err)
        self.assertIn("рівно одне", S.call("collect", {})["error"])
        self.assertIn("within", S.call("collect", {"source": "roads"})["error"])

    def test_fast(self):
        refs = [[37.0 + i * 1e-5, 48.05] for i in range(5000)]
        t = time.perf_counter()
        c = ok("collect", refs=refs)
        self.assertLess(time.perf_counter() - t, 1.0)
        self.assertEqual((c["type"], c["count"]), ("MultiPoint", 5000))


class Pick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # три кола: мале на вершині, велике в низині, середнє посередині
        cls.circles = [ok("shape", kind="circle", center=c, radius_m=r)["id"]
                       for c, r in ((list(PEAK), 300), ([37.02, 48.03], 900), ([37.03, 48.08], 600))]
        cls.multi = ok("collect", refs=cls.circles)["id"]

    def test_largest_and_refs(self):
        p = ok("pick", of=self.multi, rank="largest")
        self.assertEqual(p["picked"][0]["ref"], f"{self.multi}/1")
        self.assertTrue(geom(p["id"]).equals(geom(self.circles[1])))
        for k in (1, 2, 3):   # «of/k» розв'язується в ту саму частину, що й обрана
            q = ok("pick", of=self.multi, rank="smallest", n=3)["picked"]
            self.assertTrue(geom(next(x["ref"] for x in q if x["ref"].endswith(f"/{k}"))).equals(geom(f"{self.multi}/{k}")))
        two = ok("pick", of=self.multi, rank="smallest", n=2)
        self.assertEqual((two["type"], [x["ref"] for x in two["picked"]]), ("MultiPolygon", [f"{self.multi}/3", f"{self.multi}/2"]))

    def test_nearest_highest_lowest(self):
        p = ok("pick", of=self.multi, rank="nearest", near=[37.03, 48.081])
        self.assertTrue(geom(p["id"]).equals(geom(self.circles[2])))
        self.assertLess(p["picked"][0]["distance_m"], 1)
        hi = ok("pick", of=self.multi, rank="highest")
        self.assertTrue(geom(hi["id"]).equals(geom(self.circles[0])))
        self.assertAlmostEqual(hi["picked"][0]["elevation_m"], 230, delta=3)
        lo = ok("pick", of=self.multi, rank="lowest")
        self.assertTrue(geom(lo["id"]).equals(geom(self.circles[1])))

    def test_features_points(self):
        pts = ok("collect", refs=[list(PEAK), [37.02, 48.03], [37.09, 48.01]])["id"]
        self.assertTrue(geom(ok("pick", of=pts, rank="highest")["id"]).equals(geom(f"{pts}/1")))
        self.assertIn("точки", S.call("pick", {"of": pts, "rank": "largest"})["error"])
        self.assertIn("near", S.call("pick", {"of": pts, "rank": "nearest"})["error"])
        peaks = ok("features", within=ZONE, kind="peak")["id"]
        self.assertAlmostEqual(ok("pick", of=peaks, rank="highest")["picked"][0]["elevation_m"], 230, delta=5)

    def test_select_and_speed(self):
        sel = ok("select", within=ZONE, cover="ліс")["id"]
        self.assertEqual(ok("pick", of=sel, rank="largest")["picked"][0]["ref"], f"{sel}/1")
        many = ok("collect", refs=[[37.002 + (i % 20) * 0.0048, 48.002 + (i // 20) * 0.0095] for i in range(200)])["id"]
        zones = ok("derive", op="buffer", of=many, distance_m=100)["id"]
        for rank in ("highest", "largest", "nearest"):
            t = time.perf_counter()
            p = ok("pick", of=zones, rank=rank, near=list(PEAK), n=3)
            self.assertLess(time.perf_counter() - t, 1.0, rank)
            self.assertEqual(len(p["picked"]), 3)


if __name__ == "__main__":
    unittest.main()


class CollectAsPointsTest(unittest.TestCase):
    def test_lines_to_points(self):
        from geo.service import GeoService
        s = GeoService()
        l1 = s.call("shape", {"kind": "line", "points": [[37.0, 48.0], [37.1, 48.0]]}, src="ui")["id"]
        l2 = s.call("shape", {"kind": "line", "points": [[37.0, 48.1], [37.1, 48.1]]}, src="ui")["id"]
        r = s.call("collect", {"refs": [l1, l2], "as_points": True}, src="ui")
        self.assertEqual(r["type"], "MultiPoint")
        self.assertEqual(r["count"], 2)
