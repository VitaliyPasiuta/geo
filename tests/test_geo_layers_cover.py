import json
import tempfile
import unittest
from shapely.geometry import LineString, Point, box
from geo.layers import cover, landform, select, soil
from geo.layers.region import LayerMissing, OutsideRegion, Region
from tests.region_fixture import BBOX, build_region


def _landform_ready() -> bool:
    try:
        landform.landform_grid(None)
    except NotImplementedError:
        return False
    except Exception:
        return True
    return True


class CoverSoilSelectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.region = Region(build_region(cls.tmp.name))
        cls.tmp2 = tempfile.TemporaryDirectory()
        cls.dem_only = Region(build_region(cls.tmp2.name, layers=("dem",), name="demonly"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup(); cls.tmp2.cleanup()

    def test_zone_west_half(self):
        r = cover.composition(self.region, box(37.0, 48.0, 37.05, 48.1))
        json.dumps(r, ensure_ascii=False)
        shares = {c["name"]: c["share"] for c in r["classes"]}
        self.assertAlmostEqual(sum(shares.values()), 1, places=3)
        self.assertAlmostEqual(shares["вода"], 120 / 11057, delta=0.002)        # смуга ±60 м на 11 км
        self.assertAlmostEqual(shares["ліс"], 1 - shares["вода"], places=3)
        self.assertAlmostEqual(r["total_km2"], 41.4, delta=0.3)
        self.assertAlmostEqual(r["canopy"]["share_over_5m"], shares["ліс"], delta=0.002)
        self.assertAlmostEqual(r["forest_loss"]["since_2021_km2"], 0.82, delta=0.05)  # квадрат 0,01° × 0,01°
        self.assertEqual(list(r["forest_loss"]["by_year"]), ["2022"])
        self.assertIn("warning", r["forest_loss"])

    def test_line_and_point(self):
        r = cover.composition(self.region, LineString([(37.01, 48.05), (37.09, 48.05)]))
        self.assertAlmostEqual(r["length_km"], 5.96, delta=0.02)
        self.assertEqual([s["name"] for s in r["segments"]], ["ліс", "рілля"])
        self.assertAlmostEqual(r["segments"][0]["to_km"], 2.98, delta=0.03)       # межа на lon 37.05
        r = cover.composition(self.region, LineString([(37.03, 48.0), (37.03, 48.1)]))
        self.assertEqual([s["name"] for s in r["segments"]], ["ліс", "вода", "ліс"])
        self.assertAlmostEqual(r["segments"][1]["to_km"] - r["segments"][1]["from_km"], 0.12, delta=0.03)
        p = cover.composition(self.region, Point(37.02, 48.06))
        self.assertEqual((p["name"], p["canopy_m"]), ("ліс", 15.0))
        self.assertEqual(p["around_100m"], [{"name": "ліс", "share": 1.0}])

    def test_runs_merge(self):
        keys = [1] * 50 + [2] * 3 + [1] * 50 + [3] * 20                            # 30 м вкраплення зникає
        lo = [i * 10.0 for i in range(len(keys))]
        out = cover.runs(keys, lo, [a + 10 for a in lo], 100.0, 30)
        self.assertEqual([(k, a, b) for k, a, b in out], [(1, 0.0, 1030.0), (3, 1030.0, 1230.0)])
        self.assertEqual(len(cover.runs(list(range(100)) * 1, [i * 200.0 for i in range(100)],
                                        [i * 200.0 + 200 for i in range(100)], 100.0, 30)), 30)

    def test_missing_and_outside(self):
        with self.assertRaises(LayerMissing):
            cover.composition(self.dem_only, box(37.0, 48.0, 37.05, 48.1))
        with self.assertRaises(LayerMissing):
            soil.composition(self.dem_only, Point(37.02, 48.06))
        with self.assertRaises(OutsideRegion):
            cover.composition(self.region, box(36.0, 47.0, 36.1, 47.1))
        r = cover.composition(Region(build_region(tempfile.mkdtemp(dir=self.tmp.name), layers=("cover",), name="c")),
                              box(37.0, 48.0, 37.05, 48.1))
        self.assertIn("missing", r["canopy"])
        self.assertIn("missing", r["forest_loss"])

    def test_soil(self):
        self.assertEqual(soil.texture_class(30, 20, 50), "пилувато-глинистий суглинок")
        self.assertEqual(soil.texture_class(20, 40, 40), "суглинок")
        self.assertEqual(soil.texture_class(5, 90, 5), "пісок")
        self.assertEqual(soil.texture_class(10, 65, 25), "супісок")
        self.assertEqual(soil.texture_class(60, 20, 20), "глина")
        self.assertEqual(soil.texture_class(37, 50, 13), "піщана глина")
        for g in (box(*BBOX), LineString([(37.01, 48.05), (37.09, 48.05)]), Point(37.02, 48.06)):
            r = soil.composition(self.region, g)
            self.assertEqual((r["clay_pct"], r["sand_pct"], r["silt_pct"], r["texture"]), (30.0, 20.0, 50.0, "пилувато-глинистий суглинок"))
            self.assertEqual(r["note"], soil.NOTE)
        self.assertEqual(len(soil.composition(self.region, LineString([(37.01, 48.05), (37.09, 48.05)]))["segments"]), 1)

    def test_select_forest_flat_far_from_roads(self):
        r = select.find(self.region, box(*BBOX), cover=["ліс"], slope_max_pct=10, road_dist_min_m=300)
        g = r["geometry"]
        self.assertIsNotNone(g)
        self.assertLess(g.bounds[2], 37.05 - 0.0035)                               # 300 м ≈ 0.004° від дороги lon 37.05
        self.assertGreater(g.bounds[2], 37.05 - 0.0050)
        self.assertFalse(g.intersects(LineString([(37.0, 48.09), (37.05, 48.09)]).buffer(0.0025)))
        self.assertFalse(g.intersects(LineString([(37.0, 48.03), (37.05, 48.03)]).buffer(0.0004)))   # вода — не ліс
        self.assertTrue(0.3 < r["share_of_zone"] < 0.5, r["share_of_zone"])
        self.assertEqual(r["conditions"], "ліс; схил до 10 %; далі 300 м від доріг")
        self.assertLessEqual(r["res_m"], 31)

    def test_select_near_water_and_errors(self):
        r = select.find(self.region, box(37.06, 48.0, 37.1, 48.06), cover=[40], water_dist_max_m=200)
        self.assertTrue(r["geometry"].within(box(37.06, 48.0, 37.1, 48.06)))
        self.assertTrue(48.03 - 0.003 < r["geometry"].bounds[1] and r["geometry"].bounds[3] < 48.03 + 0.003)
        self.assertIsNone(select.find(self.region, box(37.06, 48.0, 37.1, 48.06), cover=["ліс"])["geometry"])
        with self.assertRaises(ValueError):
            select.find(self.region, box(*BBOX), cover=["джунглі"])
        with self.assertRaises(LayerMissing):
            select.find(self.dem_only, box(*BBOX), cover=["ліс"])

    @unittest.skipIf(not _landform_ready(), "landform.landform_grid ще не реалізовано")
    def test_select_landform(self):
        r = select.find(self.region, box(*BBOX), landform=["вершина"], min_area_m2=1000)
        self.assertTrue(r["geometry"].within(box(37.065, 48.065, 37.085, 48.085)))   # вершина пагорба 37.075, 48.075
        self.assertEqual(r["conditions"], "вершина")

    @unittest.skipIf(_landform_ready(), "landform уже реалізовано")
    def test_select_landform_unavailable(self):
        with self.assertRaises(ValueError):
            select.find(self.region, box(*BBOX), landform=["вершина"])


if __name__ == "__main__":
    unittest.main()
