"""Маршрути локальної підкладки: вектори району за рамкою, підписи місць, тайли рельєфу й покриву (синтетичний район)."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

import geo.api as GA
from tests.region_fixture import BBOX, build_region

TMP = ENV = None
BB = ",".join(map(str, BBOX))


def setUpModule():
    global TMP, ENV
    TMP = tempfile.mkdtemp(prefix="geo-local-map-")
    ENV = mock.patch.dict(os.environ, {"GEO_REGION_DIR": build_region(os.path.join(TMP, "reg"))})
    ENV.start()


def tearDownModule():
    ENV.stop()
    shutil.rmtree(TMP, ignore_errors=True)


class LocalMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        GA._SVC = None
        app = FastAPI()
        app.include_router(GA.router)
        cls.c = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        GA._SVC = None

    def test_vector_bbox(self):
        fc = self.c.get(f"/api/geo/vector/roads.geojson?bbox={BB}&z=13").json()
        self.assertEqual({f["properties"]["class"] for f in fc["features"]}, {"tertiary", "track"})   # колія з мостом — кілька відрізків
        self.assertFalse(fc["truncated"])
        self.assertEqual(fc["features"][0]["geometry"]["type"], "LineString")
        low = self.c.get(f"/api/geo/vector/roads.geojson?bbox={BB}&z=9").json()   # z 9: головні й ґрунтові (track), головні першими
        self.assertEqual(low["features"][0]["properties"]["class"], "tertiary")
        self.assertEqual({f["properties"]["class"] for f in low["features"]}, {"tertiary", "track"})
        top = self.c.get(f"/api/geo/vector/roads.geojson?bbox={BB}&z=7").json()   # нижче z 9 — лише головні
        self.assertEqual([f["properties"]["class"] for f in top["features"]], ["tertiary"])
        water = self.c.get(f"/api/geo/vector/water.geojson?bbox={BB}&z=12").json()
        self.assertIn("Тестова", [f["properties"].get("name") for f in water["features"]])
        self.assertEqual(self.c.get("/api/geo/vector/roads.geojson?bbox=30,40,30.1,40.1").json()["features"], [])

    def test_vector_cap_and_errors(self):
        with mock.patch.object(GA, "VECTOR_MAX", 1):
            fc = self.c.get(f"/api/geo/vector/roads.geojson?bbox={BB}&z=13").json()
        self.assertEqual((len(fc["features"]), fc["truncated"]), (1, True))
        self.assertEqual(self.c.get("/api/geo/vector/roads.geojson?bbox=1,2,3").status_code, 400)
        self.assertEqual(self.c.get(f"/api/geo/vector/power.geojson?bbox={BB}").status_code, 404)

    def test_tiles(self):
        r = self.c.get("/api/geo/terrain/12/2469/1422.png")
        self.assertEqual((r.status_code, r.content[:4], r.headers["content-type"]), (200, b"\x89PNG", "image/png"))
        self.assertEqual(self.c.get("/api/geo/terrain/2/9/0.png").status_code, 400)
        r = self.c.get("/api/geo/basemap/12/2469/1422.png")
        self.assertEqual((r.status_code, r.content[:4]), (200, b"\x89PNG"))
        self.assertEqual(self.c.get("/api/geo/basemap/2/0/9.png").status_code, 400)

    def test_places(self):
        fc = self.c.get("/api/geo/places.geojson?bbox=37,48,38,49&limit=3").json()
        self.assertLessEqual(len(fc["features"]), 3)
        ranks = [f["properties"]["rank"] for f in fc["features"]]
        self.assertEqual(ranks, sorted(ranks))
        self.assertEqual(self.c.get("/api/geo/places.geojson?bbox=0,0,1").status_code, 400)


if __name__ == "__main__":
    unittest.main()
