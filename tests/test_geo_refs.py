"""Усе, що називають terrain / select / features / profile, має ref, який розв'язується (tests/region_fixture)."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

from geo import ops
from geo.service import GeoService
from shapely.geometry import Point
from tests.region_fixture import BBOX, PEAK, VALLEY_LAT, build_region

TMP = ENV = S = ZONE = None


def setUpModule():
    global TMP, ENV, S, ZONE
    TMP = tempfile.mkdtemp(prefix="geo-b2-producers-")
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


def dist_m(a, b):
    return ops.distance_m(a, b)


class Producers(unittest.TestCase):
    def test_features_peak_refs(self):
        f = ok("features", within=ZONE, kind="peak")
        self.assertTrue(f["top"])
        top = f["top"][0]
        p = S._geom(top["ref"])
        self.assertEqual(p.geom_type, "Point")
        self.assertLess(dist_m(p, Point(*PEAK)), 100)
        self.assertGreater(top["elevation_m"], 220)
        self.assertEqual([t["ref"] for t in f["top"]], [f"{f['id']}/{k}" for k in range(1, len(f["top"]) + 1)])

    def test_features_polygon_refs_follow_area(self):
        f = ok("features", within=ZONE, kind="flat")
        for t in f["top"]:
            g = S._geom(t["ref"])
            self.assertAlmostEqual(ops.measure(g)["area_m2"] / 1e6, t["area_km2"], delta=max(0.05 * t["area_km2"], 0.01))

    def test_select_largest(self):
        s = ok("select", within=ZONE, cover="ліс")
        areas = [x["area_km2"] for x in s["largest"]]
        self.assertEqual(areas, sorted(areas, reverse=True))
        self.assertEqual(s["largest"][0]["ref"], f"{s['id']}/1")
        for x in s["largest"]:
            self.assertAlmostEqual(ops.measure(S._geom(x["ref"]))["area_m2"] / 1e6, x["area_km2"], delta=0.001)

    def test_profile_crossing_at_bridge(self):
        ln = ok("shape", kind="line", points=[[37.05, 48.01], [37.05, 48.05]])["id"]
        p = ok("profile", target=ln)
        self.assertEqual(p["line"], ln)
        br = [c for c in p["crossings"] if c["bridge"]]
        self.assertTrue(br)
        self.assertLess(dist_m(S._geom(br[0]["ref"]), Point(37.05, VALLEY_LAT)), 30)
        for k in p["key_points"]:
            self.assertTrue(k["ref"].startswith(f"{ln}@"))
            S._geom(k["ref"])

    def test_terrain_find_hints(self):
        t = ok("terrain", target=ZONE, aspects=["water", "roads"])
        self.assertGreaterEqual(t["roads"]["bridges"], 1)
        hit = ok("find", **t["roads"]["find"]["bridges"])
        self.assertGreaterEqual(hit["count"], 1)
        hit = ok("find", **t["water"]["find"]["bridges"])
        self.assertEqual(hit["count"], t["water"]["bridges"])
        river = next(r for r in t["water"]["rivers"] if r["name"] == "Тестова")
        self.assertEqual(ok("find", **river["find"])["count"], 1)

    def test_terrain_line_crossing_refs(self):
        ln = ok("shape", kind="line", points=[[37.05, 48.01], [37.05, 48.05]])["id"]
        t = ok("terrain", target=ln, aspects=["water"])
        c = t["water"]["crossings"][0]
        self.assertLess(dist_m(S._geom(c["ref"]), Point(37.05, VALLEY_LAT)), 30)



if __name__ == "__main__":
    unittest.main()
