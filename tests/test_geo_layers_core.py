import tempfile
import unittest
import numpy as np
from shapely.geometry import box
from geo.layers import raster, vector
from geo.layers.region import Region, LayerMissing, OutsideRegion
from tests.region_fixture import build_region, PEAK


class RegionCoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.region = Region(build_region(cls.tmp.name))
        cls.tmp2 = tempfile.TemporaryDirectory()
        cls.dem_only = Region(build_region(cls.tmp2.name, layers=("dem",), name="demonly"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup(); cls.tmp2.cleanup()

    def test_info_and_missing_layer(self):
        self.assertIn("cover", self.region.present())
        self.assertEqual(self.dem_only.present(), ["dem"])
        with self.assertRaises(LayerMissing):
            raster.read(self.dem_only, "cover", (37.0, 48.0, 37.1, 48.1))
        with self.assertRaises(OutsideRegion):
            self.region.check(36.5, 48.05)

    def test_read_window_and_alignment(self):
        dem = raster.read(self.region, "dem", (37.06, 48.06, 37.09, 48.09))
        self.assertAlmostEqual(float(np.nanmax(dem.data)), 230, delta=3)        # вершина пагорба
        cov = raster.read(self.region, "cover", None, like=dem)
        self.assertEqual(cov.shape, dem.shape)
        self.assertTrue(set(np.unique(cov.data[~np.isnan(cov.data)])) <= {40.0, 50.0})

    def test_decimation_and_sample(self):
        w = raster.read(self.region, "cover", (37.0, 48.0, 37.1, 48.1), max_cells=10_000)
        self.assertLessEqual(w.data.size, 10_000 * 1.05)
        self.assertGreater(w.dx_m, 20)
        v = raster.sample(self.region, "dem", [PEAK[0], 36.0], [PEAK[1], 48.0])
        self.assertAlmostEqual(float(v[0]), 230, delta=2)
        self.assertTrue(np.isnan(v[1]))

    def test_slope_aspect(self):
        dem = raster.read(self.region, "dem", (37.06, 48.06, 37.09, 48.09))
        s, a = raster.slope_pct(dem), raster.aspect_deg(dem)
        r, c = (int(round(x)) for x in dem.lonlat_to_rc(PEAK[0] + 0.008, PEAK[1]))   # східний схил пагорба
        self.assertGreater(s[r, c], 3)
        self.assertTrue(45 < a[r, c] < 135, a[r, c])                                   # спадає на схід

    def test_vector_query(self):
        hits = vector.query(self.region, "roads", geom=box(37.04, 48.02, 37.06, 48.04))
        self.assertEqual(len(hits), 3)
        self.assertTrue(any(p.get("bridge") == "yes" for _, p in hits))
        self.assertEqual(vector.count(self.region, "water", (37.0, 48.0, 37.1, 48.1)), 2)


if __name__ == "__main__":
    unittest.main()
