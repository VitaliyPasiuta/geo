import tempfile
import unittest
from shapely.geometry import Point, box
from geo.layers import visibility as vis
from geo.layers.region import Region, OutsideRegion
from geo.ops import WINDS
from tests.region_fixture import build_region, PEAK, VALLEY_LAT

CROPLAND = box(37.05, 48.0, 37.1, 48.1)
FOREST_INNER = box(37.0, 48.04, 37.04, 48.1)   # глибше 700 м від узлісся


def km2(geom, area):
    return 0.0 if geom is None else geom.intersection(area).area * 74_000 * 110_574 / 1e6


class VisibilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.tmp2 = tempfile.TemporaryDirectory(), tempfile.TemporaryDirectory()
        cls.region = Region(build_region(cls.tmp.name))
        cls.dem_only = Region(build_region(cls.tmp2.name, layers=("dem",), name="demonly"))
        cls.veg = vis.viewshed(cls.region, *PEAK, range_m=6000)
        cls.bare = vis.viewshed(cls.region, *PEAK, range_m=6000, vegetation=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup(); cls.tmp2.cleanup()

    def test_hilltop_sees_cropland(self):
        r = self.veg
        self.assertTrue(r["vegetation_used"]); self.assertFalse(r["observer_under_canopy"])
        self.assertGreater(km2(r["geometry"], CROPLAND), 5)
        self.assertTrue(r["geometry"].contains(Point(37.09, 48.04)))
        self.assertAlmostEqual(r["observer_elevation_m"], 230, delta=1)
        self.assertEqual(list(r["by_direction"]), WINDS)
        self.assertGreater(r["by_direction"]["південь"], 0.3)
        self.assertLess(r["elapsed_ms"], 1000)
        self.assertEqual([s["layer"] for s in r["sources"]], ["dem", "cover", "canopy"])

    def test_vegetation_hides_forest_interior(self):
        self.assertLess(km2(self.veg["geometry"], FOREST_INNER), 0.05)
        self.assertGreater(km2(self.bare["geometry"], FOREST_INNER), 3)
        self.assertGreater(self.bare["visible_area_km2"], self.veg["visible_area_km2"])
        self.assertFalse(self.bare["vegetation_used"])

    def test_observer_in_forest_is_limited(self):
        r = vis.viewshed(self.region, 37.02, 48.06, range_m=3000)
        self.assertTrue(r["observer_under_canopy"])
        self.assertLess(r["visible_area_km2"], 0.02)
        self.assertTrue(any("під кронами" in a for a in r["assumptions"]))

    def test_missing_canopy_layer(self):
        r = vis.viewshed(self.dem_only, *PEAK, range_m=6000)
        self.assertFalse(r["vegetation_used"])
        self.assertTrue(any("рослинність не врахована" in a for a in r["assumptions"]))
        self.assertAlmostEqual(r["visible_area_km2"], self.bare["visible_area_km2"], delta=0.01)

    def test_line_of_sight(self):
        down = vis.line_of_sight(self.region, PEAK, (PEAK[0], VALLEY_LAT))
        self.assertFalse(down["visible"]); self.assertEqual(down["blocker"], "рельєф")
        self.assertLess(down["clearance_m"], 0); self.assertLess(down["blocked_at_m"], down["distance_m"])
        into = vis.line_of_sight(self.region, PEAK, (37.03, 48.075))
        self.assertFalse(into["visible"]); self.assertEqual(into["blocker"], "рослинність")
        self.assertTrue(vis.line_of_sight(self.region, PEAK, (37.03, 48.075), vegetation=False)["visible"])
        self.assertTrue(vis.line_of_sight(self.region, PEAK, (37.09, 48.04))["visible"])
        with self.assertRaises(OutsideRegion):
            vis.viewshed(self.region, 36.5, 48.05)


if __name__ == "__main__":
    unittest.main()
