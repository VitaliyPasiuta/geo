import struct
import tempfile
import unittest
import zlib
import numpy as np
from geo.layers import render
from geo.layers.cover import COLORS
from geo.layers.region import Region
import math
from tests.region_fixture import PEAK, build_region, dem_value


def decode(data: bytes) -> np.ndarray:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    i, idat = 8, b""
    while i < len(data):
        n = struct.unpack(">I", data[i:i + 4])[0]
        if data[i + 4:i + 8] == b"IDAT":
            idat += data[i + 8:i + 8 + n]
        i += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, w * 4 + 1)
    assert (raw[:, 0] == 0).all()
    return raw[:, 1:].reshape(h, w, 4)


def rgb(hex_):
    return [int(hex_[i:i + 2], 16) for i in (1, 3, 5)]


class RenderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.region = Region(build_region(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_size_and_signature(self):
        for layer in render.RENDERABLE:
            data = render.png(self.region, layer, (37.0, 48.0, 37.1, 48.1), 200, 150)
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(decode(data).shape, (150, 200, 4), layer)

    def test_cover_colours_and_transparency(self):
        # рамка ширша за район: захід і південь поза даними
        img = decode(render.png(self.region, "cover", (36.95, 47.95, 37.1, 48.1), 300, 300))
        self.assertTrue((img[:, :50, 3] == 0).all())      # lon < 37.0
        self.assertTrue((img[-50:, :, 3] == 0).all())     # lat < 48.0
        self.assertEqual(img[30, 120, :3].tolist(), rgb(COLORS[10]))   # 37.01, 48.09 — ліс
        self.assertEqual(img[30, 280, :3].tolist(), rgb(COLORS[40]))   # 37.09, 48.09 — рілля
        self.assertEqual(img[30, 280, 3], 255)

    def test_other_layers_paint_something(self):
        b = (37.0, 48.0, 37.1, 48.1)
        loss = decode(render.png(self.region, "forest_loss", b, 100, 100))
        self.assertEqual(loss[25, 15, :3].tolist(), rgb(render.LOSS[0][1]))   # 2022 → свіжа втрата
        self.assertEqual(loss[60, 60, 3], 0)
        canopy = decode(render.png(self.region, "canopy", b, 100, 100))
        self.assertEqual(canopy[10, 20, 3], 255)
        self.assertEqual(canopy[10, 80, 3], 0)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            render.png(self.region, "roads", (37.0, 48.0, 37.1, 48.1), 10, 10)
        with self.assertRaises(ValueError):
            render.png(self.region, "cover", (37.0, 48.0, 37.1, 48.1), 0, 10)

    def test_legend(self):
        lg = render.legend(self.region, "cover")
        self.assertEqual((lg["source"], lg["year"]), ("synthetic WorldCover", "2021"))
        self.assertIn({"label": "ліс", "color": COLORS[10]}, lg["items"])
        self.assertEqual(render.legend(self.region, "slope")["source"], "synthetic DEM")
        clay = render.legend(self.region, "soil_clay")
        self.assertEqual(clay["units"], "%")
        self.assertTrue(clay["ramp"])
        for layer in render.RENDERABLE:
            self.assertTrue(render.legend(self.region, layer)["title"])

    def test_terrarium_tile_round_trip(self):
        z = 12
        n = 2 ** z
        x = int((PEAK[0] + 180) / 360 * n)
        y = int((1 - math.asinh(math.tan(math.radians(PEAK[1]))) / math.pi) / 2 * n)
        img = decode(render.terrarium_tile(self.region, z, x, y))
        self.assertEqual(img.shape, (256, 256, 4))
        self.assertTrue((img[..., 3] == 255).all())
        hgt = img[..., 0] * 256.0 + img[..., 1] + img[..., 2] / 256.0 - 32768
        lon0, lat0, lon1, lat1 = render.tile_bbox(z, x, y)
        col = int((PEAK[0] - lon0) / (lon1 - lon0) * 256)
        my = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
        row = int((my(lat1) - my(PEAK[1])) / (my(lat1) - my(lat0)) * 256)
        lon_c = lon0 + (col + 0.5) / 256 * (lon1 - lon0)
        lat_c = math.degrees(2 * math.atan(math.exp(my(lat1) - (row + 0.5) / 256 * (my(lat1) - my(lat0)))) - math.pi / 2)
        self.assertAlmostEqual(hgt[row, col], dem_value(lon_c, lat_c), delta=1.0)
        self.assertGreater(hgt[row, col], 225)                       # вершина пагорба ≈ 230 м

    def test_base_tile(self):
        z, x, y = 12, 2469, 1422                                      # ≈ 37.04, 48.07: ліс у заході району
        img = decode(render.base_tile(self.region, z, x, y))
        self.assertEqual(img.shape, (256, 256, 4))
        self.assertIn(img[128, 128, :3].tolist(), [rgb(c) for c in render.BASE_COLORS.values()])
        self.assertEqual(decode(render.base_tile(self.region, 10, 0, 0))[0, 0, 3], 0)   # поза районом — прозоро

    def test_terrarium_outside_and_bad_tile(self):
        img = decode(render.terrarium_tile(self.region, 10, 0, 0))   # далеко від району
        self.assertEqual(img[0, 0].tolist(), [128, 0, 0, 255])       # 0 м
        with self.assertRaises(ValueError):
            render.terrarium_tile(self.region, 2, 4, 0)


if __name__ == "__main__":
    unittest.main()
