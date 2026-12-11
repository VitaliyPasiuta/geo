import tempfile
import unittest
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, box
from geo import keys, ops
from geo.layers.region import LayerMissing, Region
from tests.region_fixture import PEAK, build_region

START = (37.0, 48.05)
END = ops.offset(*START, 90, 5200)
LINE = LineString([START, END])


def at(along_m, side_m=0.0):
    lon, lat = ops.offset(*START, 90, along_m)
    return ops.offset(lon, lat, 0, side_m) if side_m else (lon, lat)


def pts(*items):
    xy = np.array([at(*i) for i in items], float)
    return xy[:, 0], xy[:, 1]


class AlongTest(unittest.TestCase):
    def test_bins_offset_and_ends(self):
        lon, lat = pts((250,), (750, 150), (4999,), (5150, -50), (2600, 300), (-50,), (-5, 100), (5260,), (5300, 10))
        v, meta = keys.along(LINE, lon, lat, 500, 200)
        np.testing.assert_array_equal(v[:5], [0, 500, 4500, 5000, np.nan])  # 2600/300 — поза коридором
        self.assertTrue(np.isnan(v[5:]).all())                               # за торцями — не на 0 і не на кінці
        self.assertEqual(meta["excluded"], 5)
        self.assertAlmostEqual(meta["length_m"], 5200, delta=5)
        self.assertEqual(meta["n_bins"], 11)
        b = keys.bins(meta["length_m"], meta["step_m"])
        self.assertAlmostEqual(b[-1][1] - b[-1][0], 200, delta=5)   # неповний останній
        with self.assertRaises(ValueError):   # надто дрібний крок — помилка, а не мільйон ділянок у відповіді
            keys.bins(meta["length_m"], 1)
        self.assertEqual(meta["warnings"], [])

    def test_multiline_and_loop(self):
        mid = ops.offset(*START, 90, 2000)
        v, _ = keys.along(MultiLineString([[START, mid], [mid, END]]), *pts((2100,)), 500, 100)
        self.assertEqual(v[0], 2000)
        with self.assertRaises(ValueError):
            keys.along(MultiLineString([[START, mid], [at(3000), END]]), *pts((10,)), 500, 100)
        loop = LineString([START, at(2000), at(1000, 800), at(1000, -500)])
        self.assertTrue(keys.along(loop, *pts((10,)), 500, 100)[1]["warnings"])
        with self.assertRaises(ValueError):
            keys.along(LINE, *pts((10,)), 500, 0)

    def test_along_bins(self):
        bins = keys.along_bins(LINE, 500, 200)
        self.assertEqual(len(bins), 11)
        lon, lat = pts((250, 100), (1750, -150), (5100, 50))
        v, _ = keys.along(LINE, lon, lat, 500, 200)
        polys = dict(bins)
        for x, y, b in zip(lon, lat, v):
            self.assertTrue(polys[b].contains(Point(x, y)))
            self.assertEqual(sum(p.contains(Point(x, y)) for p in polys.values()), 1)


class KeysTest(unittest.TestCase):
    def test_dist(self):
        poly = box(37.0, 48.0, 37.01, 48.01)
        lon, lat = np.array([37.005, 37.0105, 37.02]), np.array([48.005, 48.005, 48.005])
        d = keys.dist(poly, lon, lat)
        self.assertEqual(d[0], 0)
        self.assertAlmostEqual(d[1], 37.2, delta=1)
        self.assertAlmostEqual(d[2], 745, delta=5)
        self.assertEqual(list(keys.dist(poly, lon, lat, [50, 200, 1000])), ["0–50", "0–50", "200–1000"])
        self.assertEqual(keys.dist(poly, [37.05], [48.005], [50, 200, 1000])[0], ">1000")

    def test_zone_order(self):
        named = {"a": box(37.0, 48.0, 37.02, 48.02), "b": box(37.01, 48.01, 37.03, 48.03)}
        z = keys.zone(named, np.array([37.015, 37.005, 37.025, 37.05]), np.array([48.015, 48.005, 48.025, 48.05]))
        self.assertEqual(list(z), ["a", "a", "b", None])
        self.assertEqual(keys.zone(dict(reversed(named.items())), [37.015], [48.015])[0], "b")

    def test_background(self):
        zone = ops.buffer_m(Point(37.0, 48.0), 1000)
        lon, lat = keys.background(zone, 50)
        self.assertAlmostEqual(len(lon) / (ops.area_m2(zone) / 2500), 1, delta=0.02)
        self.assertTrue(all(zone.contains(Point(x, y)) for x, y in zip(lon, lat)))
        with self.assertRaisesRegex(ValueError, "найменший допустимий крок"):
            keys.background(zone, 1, max_points=1000)
        with self.assertRaises(ValueError):
            keys.background(LINE, 50)

    def test_parse_and_label(self):
        s = {"key": "along", "of": "ln5", "step_m": 500, "max_offset_m": 200}
        self.assertEqual(keys.parse(s)["step_m"], 500.0)
        self.assertEqual(keys.label(s), "along:ln5:500")
        self.assertEqual(keys.label({"key": "dist", "of": "roads", "bins_m": [50, 200]}), "dist:roads")
        self.assertEqual(keys.parse({"key": "zone", "of": "pg1"})["of"], ["pg1"])
        self.assertEqual(keys.label({"key": "terrain", "of": "slope"}), "terrain:slope")
        for bad in ({"key": "nope"}, "along", {"key": "along", "of": "ln5", "step_m": 500},
                    {"key": "along", "of": "ln5", "step_m": 500, "max_offset_m": 0},
                    {"key": "dist", "of": "x", "bins_m": [200, 50]}, {"key": "dist", "of": "x", "foo": 1},
                    {"key": "zone", "of": []}, {"key": "terrain", "of": "soil"},
                    {"key": "terrain", "of": "cover", "bins": [1]}):
            with self.assertRaises(ValueError, msg=bad):
                keys.parse(bad)
        with self.assertRaisesRegex(ValueError, "along, dist, zone, terrain"):
            keys.parse({"key": "nope"})


class TerrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.region = Region(build_region(cls.tmp.name, layers=("dem", "cover")))
        cls.tmp2 = tempfile.TemporaryDirectory()
        cls.nodem = Region(build_region(cls.tmp2.name, layers=("cover",), name="nodem"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup(); cls.tmp2.cleanup()

    def test_values(self):
        lon, lat = np.array([PEAK[0], 37.01, PEAK[0] + 0.01]), np.array([PEAK[1], 48.09, PEAK[1]])
        e = keys.terrain(self.region, "elev", lon, lat)
        self.assertAlmostEqual(e[0], 230, delta=3)
        self.assertAlmostEqual(e[1], 150, delta=1)
        s = keys.terrain(self.region, "slope", lon, lat)
        self.assertLess(s[0], 2)
        self.assertLess(s[1], 0.5)
        self.assertGreater(s[2], 5)                                  # схід схилу пагорба
        self.assertEqual(list(keys.terrain(self.region, "slope", lon, lat, [2, 5])), ["0–2", "0–2", ">5"])
        self.assertEqual(list(keys.terrain(self.region, "aspect", lon, lat))[1:], [keys.FLAT, "схід"])
        self.assertEqual(list(keys.terrain(self.region, "cover", [37.01, 37.09], [48.09, 48.09])), ["ліс", "рілля"])

    def test_missing_layer(self):
        with self.assertRaises(LayerMissing):
            keys.terrain(self.nodem, "slope", [37.01], [48.09])
        with self.assertRaises(LayerMissing):
            keys.terrain(self.nodem, "elev", [37.01], [48.09])


if __name__ == "__main__":
    unittest.main()
