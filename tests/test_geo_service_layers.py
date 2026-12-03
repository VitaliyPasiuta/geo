"""Інструменти шарів місцевості в GeoService і HTTP-маршрути шарів на синтетичному районі (tests/region_fixture)."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

import geo.api as GA
from geo.service import GeoService
from tests.region_fixture import BBOX, PEAK, build_region

TMP = ENV = S = ZONE = None


def setUpModule():
    global TMP, ENV, S, ZONE
    TMP = tempfile.mkdtemp(prefix="geo-svc-layers-")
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


class Tools(unittest.TestCase):
    def test_info(self):
        info = ok("info")
        self.assertEqual((info["region"]["name"], info["region"]["tiles"]), ("test", 1))
        present = {l["name"] for l in info["region"]["layers"] if l["present"]}
        self.assertTrue({"dem", "cover", "soil_clay", "roads", "water"} <= present)
        self.assertIn("terrain", info["tools"])

    def test_terrain_zone(self):
        t = ok("terrain", target=ZONE)
        self.assertEqual(set(t) - {"target", "type"}, {"cover", "relief", "water", "soil", "roads"})
        shares = {c["name"]: c["share"] for c in t["cover"]["classes"]}
        self.assertAlmostEqual(shares["ліс"], 0.5, delta=0.05)
        self.assertAlmostEqual(shares["рілля"], 0.5, delta=0.05)
        self.assertAlmostEqual(t["relief"]["elevation"]["max_m"], 230, delta=5)
        self.assertIn("суглинок", t["soil"]["texture"])
        r = t["roads"]
        self.assertEqual((r["count"], r["bridges"]), (4, 1))
        km = {c["class"]: c["length_km"] for c in r["classes"]}
        self.assertAlmostEqual(km["track"], 11.1, delta=0.2)
        self.assertAlmostEqual(km["tertiary"], 7.4, delta=0.2)
        for part in ("cover", "relief", "water", "soil", "roads"):
            self.assertTrue(all(s.get("year") for s in t[part]["sources"]), part)

    def test_terrain_point_and_line(self):
        p = ok("terrain", target=[37.02, 48.06], aspects=["cover", "roads"])
        self.assertEqual(p["cover"]["name"], "ліс")
        self.assertEqual((p["roads"]["count"], p["roads"]["strip_m"]), (0, 100))
        line = ok("shape", kind="line", points=[[37.04, 48.01], [37.04, 48.05]])["id"]
        w = ok("terrain", target=line, aspects=["water"])["water"]
        self.assertTrue(any(c["name"] == "Тестова" for c in w["crossings"]))

    def test_find_uses_region_vector(self):
        self.assertEqual(ok("find", source="roads", within=ZONE)["count"], 4)
        rail = ok("find", source="rail", near=[37.05, 48.06], nearest=1)
        self.assertAlmostEqual(rail["items"][0]["distance_m"], 1112, delta=20)
        town = ok("find", source="places", within=ZONE, where=[{"column": "class", "op": "eq", "value": "village"}])
        self.assertEqual(town["items"][0]["name"], "Тестове")

    def test_select_features_visibility_profile(self):
        sel = ok("select", within=ZONE, cover="ліс", slope_max_pct=10)
        self.assertTrue(S.store.has(sel["id"]))
        self.assertAlmostEqual(sel["share_of_zone"], 0.49, delta=0.05)
        peaks = ok("features", within=ZONE, kind="peak")
        self.assertEqual(peaks["count"], 1)
        self.assertAlmostEqual(peaks["top"][0]["elevation_m"], 230, delta=5)
        v = ok("visibility", observer=list(PEAK), range_m=2000)
        self.assertTrue(S.store.has(v["zone"]) and S.store.has(v["observer"]))
        self.assertNotIn("geometry", v)
        self.assertIn("visible", ok("sightline", a=list(PEAK), b=[37.09, 48.09]))
        line = ok("shape", kind="line", points=[[37.05, 48.0], [37.05, 48.1]])["id"]
        pr = ok("profile", target=line, n=20)
        self.assertAlmostEqual(pr["length_km"], 11.1, delta=0.1)
        self.assertEqual(len(pr["samples"]), 20)
        self.assertTrue(any(c["bridge"] for c in pr["crossings"]))

    def test_route_follows_roads(self):
        r = ok("route", a=[37.051, 48.01], b=[37.05, 48.08], name="до складу")       # уздовж дороги N–S, через міст над балкою
        self.assertAlmostEqual(r["length_km"], 7.78, delta=0.05)
        self.assertEqual((r["bridges"], [c["class"] for c in r["classes"]], r["snap_m"][1]), (1, ["track"], 0))
        self.assertAlmostEqual(r["snap_m"][0], 74, delta=3)                             # точка збоку прив'язана до дороги
        self.assertEqual(r["sources"][0]["layer"], "roads")
        line = S.store.get(r["id"])
        self.assertEqual((line.kind, line.name, line.geom.geom_type), ("route", "до складу", "LineString"))
        self.assertTrue(all(abs(x - 37.05) < 1e-6 for x, _ in line.geom.coords))        # лінія йде дорогою, а не навпростець
        self.assertEqual(ok("profile", target=r["id"], n=5)["line"], r["id"])           # маршрут — звичайна лінія сцени
        same = ok("route", a=[37.05, 48.04], b=[37.05, 48.06])                          # обидві точки на одному відрізку дороги
        self.assertAlmostEqual(same["length_km"], 2.22, delta=0.03)
        # дороги N–S і W–E у фікстурі перетинаються без спільної вершини: шляху немає — помилка, а не пряма лінія
        self.assertIn("не з'єднані", S.call("route", {"a": [37.05, 48.01], "b": [37.09, 48.09]})["error"])
        self.assertIn("mode", S.call("route", {"a": [37.05, 48.01], "b": [37.05, 48.08], "mode": "fly"})["error"])

    def test_errors(self):
        self.assertIn("поза районом", S.call("terrain", {"target": [36.5, 48.05]})["error"])
        self.assertIn("не полігон", S.call("select", {"within": [37.05, 48.05], "cover": ["ліс"]})["error"])
        self.assertIn("невідомий kind", S.call("features", {"within": ZONE, "kind": "cave"})["error"])
        self.assertIn("невідомі aspects", S.call("terrain", {"target": ZONE, "aspects": ["sky"]})["error"])
        self.assertIn("потрібна лінія", S.call("profile", {"target": ZONE})["error"])


class Http(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        GA._SVC = None
        app = FastAPI()
        app.include_router(GA.router)
        cls.c = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        GA._SVC = None

    def test_info_raster_legend(self):
        self.assertEqual(self.c.get("/api/geo/info").json()["region"]["name"], "test")
        bbox = ",".join(map(str, BBOX))
        r = self.c.get(f"/api/geo/raster/cover.png?bbox={bbox}&w=5000&h=64")
        self.assertEqual((r.status_code, r.content[:4]), (200, b"\x89PNG"))
        self.assertEqual(int.from_bytes(r.content[16:20], "big"), 2048)       # ширина обрізана до 2048
        self.assertEqual(self.c.get("/api/geo/raster/cover.png?bbox=1,2,3").status_code, 400)
        self.assertEqual(self.c.get(f"/api/geo/raster/cover.png?bbox={bbox}&w=0").status_code, 400)
        self.assertTrue(self.c.get("/api/geo/legend/cover").json()["items"])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"GEO_REGION_DIR": build_region(tmp, layers=["dem"])}):
            r = self.c.get(f"/api/geo/raster/cover.png?bbox={bbox}")
            self.assertEqual(r.status_code, 404)
            self.assertIn("не підключено", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
