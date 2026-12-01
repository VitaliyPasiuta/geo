import tempfile
import unittest
from shapely.geometry import LineString, Point, box
from geo.layers import hydro, landform
from geo.layers.region import LayerMissing, Region
from tests.region_fixture import BBOX, PEAK, VALLEY_LAT, build_region


class ReliefWaterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.region = Region(build_region(cls.tmp.name))
        cls.tmp2 = tempfile.TemporaryDirectory()
        cls.dem_only = Region(build_region(cls.tmp2.name, layers=("dem",), name="demonly"))
        cls.zone = box(*BBOX)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup(); cls.tmp2.cleanup()

    def test_describe_zone(self):
        d = landform.describe(self.region, self.zone)
        self.assertAlmostEqual(d["elevation"]["max_m"], 230, delta=3)
        self.assertLess(d["elevation"]["min_m"], 130)                        # дно балки
        self.assertEqual(d["peaks"], 1)
        self.assertEqual(d["landforms"][0]["name"], "рівнина")
        self.assertAlmostEqual(sum(c["share"] for c in d["slope"]["classes"]), 1, delta=0.01)
        self.assertEqual(len(d["aspect"]), 8)
        self.assertGreater(d["aspect"]["Пн"], d["aspect"]["Сх"])              # схили балки W–E дивляться на Пн і Пд
        self.assertNotIn("samples", landform.describe(self.region, LineString([(37.03, 48.05), (37.03, 48.01)])))

    def test_describe_point(self):
        top = landform.describe(self.region, Point(*PEAK))
        self.assertEqual(top["landform"], "вершина")
        self.assertAlmostEqual(top["elevation_m"], 230, delta=3)
        self.assertEqual(landform.describe(self.region, Point(37.03, VALLEY_LAT))["landform"], "балка")

    def test_features(self):
        peaks = landform.features(self.region, self.zone, "peak")
        self.assertEqual(len(peaks), 1)
        p = peaks[0]["geometry"]
        self.assertLess(abs(p.x - PEAK[0]) + abs(p.y - PEAK[1]), 0.002)
        self.assertAlmostEqual(peaks[0]["props"]["elevation_m"], 230, delta=3)
        v = landform.features(self.region, self.zone, "valley")[0]
        self.assertEqual(v["name"], "балка")
        for lon in (37.01, 37.05, 37.09):
            self.assertTrue(v["geometry"].contains(Point(lon, VALLEY_LAT)))
        ridge = landform.features(self.region, self.zone, "ridge")
        self.assertTrue(all(r["geometry"].bounds[1] > 48.05 for r in ridge))   # гребінь лише на пагорбі, не по бровках балки
        self.assertEqual(landform.features(self.region, self.zone, "steep"), [])
        with self.assertRaises(ValueError):
            landform.features(self.region, self.zone, "cliff")

    def test_profile_across_valley(self):
        p = landform.profile(self.region, LineString([(37.01, 48.05), (37.01, 48.01)]), n=100)
        self.assertAlmostEqual(p["length_km"], 4.42, delta=0.05)
        self.assertTrue(20 <= p["descent_m"] <= 30, p["descent_m"])
        self.assertAlmostEqual(p["ascent_m"], p["descent_m"], delta=2)
        low = next(k for k in p["key_points"] if k["what"] == "найнижча точка")
        self.assertAlmostEqual(low["dist_m"], (48.05 - VALLEY_LAT) * 110574, delta=60)
        covers = [s["cover"] for s in p["samples"]]
        self.assertEqual((covers[0], covers[-1]), ("ліс", "ліс"))
        self.assertIn("вода", covers)
        self.assertEqual(len(p["samples"]), 100)
        bent = landform.profile(self.region, LineString([(37.01, 48.05), (37.03, 48.05), (37.03, 48.01)]))
        self.assertGreater(bent["length_km"], p["length_km"] + 1)

    def test_hydro_describe(self):
        d = hydro.describe(self.region, self.zone)
        self.assertGreater(d["permanent_km2"], 0.5)
        self.assertGreater(d["seasonal_km2"], 0.03)                           # ставок
        self.assertEqual(d["rivers"][0]["name"], "Тестова")
        self.assertAlmostEqual(d["rivers"][0]["length_km"], 7.46, delta=0.1)
        self.assertAlmostEqual(d["streams_km"], 7.8, delta=0.1)
        self.assertEqual((d["bridges"], d["fords"]), (1, 0))
        m = hydro.describe(self.dem_only, self.zone)
        self.assertIn("missing", m["water_km2"]); self.assertIn("missing", m["rivers"]); self.assertIn("missing", m["bridges"])

    def test_crossings(self):
        road = hydro.crossings(self.region, LineString([(37.05, 48.0), (37.05, 48.1)]))
        self.assertEqual(len(road), 1)
        self.assertEqual((road[0]["what"], road[0]["name"], road[0]["bridge"], road[0]["seasonal"]), ("річка", "Тестова", True, False))
        self.assertAlmostEqual(road[0]["dist_m"], (VALLEY_LAT - 48.0) * 110574, delta=40)
        st = hydro.crossings(self.region, LineString([(37.0, 48.06), (37.1, 48.06)]))
        self.assertEqual([(c["what"], c["seasonal"], c["bridge"]) for c in st], [("струмок", True, False)])

    def test_drainage(self):
        lines = hydro.drainage(self.region, self.zone)
        g = lines[0]["geometry"]
        (x0, y0), (x1, y1) = g.coords[0], g.coords[-1]
        self.assertLess(abs(y0 - VALLEY_LAT) + abs(y1 - VALLEY_LAT), 0.002)
        self.assertGreater(x1, x0)                                            # тече на схід
        self.assertGreater(lines[0]["props"]["catchment_km2"], 5)
        with self.assertRaises(LayerMissing):
            hydro.crossings(self.dem_only, LineString([(37.05, 48.0), (37.05, 48.1)]))


if __name__ == "__main__":
    unittest.main()
