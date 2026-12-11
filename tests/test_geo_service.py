"""Інтеграційні тести геоядра через HTTP-роутер."""
import os
import shutil
import unittest
from unittest import mock

import duckdb
import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

import geo.api as GA
from geo import mcp_server as mcp_tools
from geo.service import TOOLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = os.path.expanduser(f"~/.cache/geo-tests-{os.getpid()}")
C: TestClient


def setUpModule():
    global C
    os.chdir(ROOT)
    GA._SVC = None
    app = FastAPI()
    app.include_router(GA.router)
    C = TestClient(app)
    os.makedirs(TMP, exist_ok=True)
    # 6000 точок рівною сіткою над районом демо: категорія, міра, час
    duckdb.connect().execute(f"""
        COPY (SELECT 37.40 + (i % 100) * 0.0012 AS lon, 48.79 + (i // 100) * 0.001 AS lat,
                     ['a', 'b', 'c'][i % 3 + 1] AS category, (i % 7)::DOUBLE AS quantity,
                     TIMESTAMP '2026-08-01 00:00:00' + INTERVAL (i) MINUTE AS ts
              FROM range(6000) t(i)) TO '{TMP}/pts.parquet' (FORMAT parquet)""")


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)
    GA._SVC = None


def call(tool, **params):
    r = C.post(f"/api/geo/call/{tool}", json=params)
    assert r.status_code == 200, (tool, r.status_code, r.text)
    return r.json()


def ok(tool, **params):
    out = call(tool, **params)
    assert "error" not in out, (tool, params, out)
    return out


def scene():
    return C.get("/api/geo/scene").json()


class GeometryScenario(unittest.TestCase):
    def test_scenario(self):
        C.post("/api/geo/clear")
        v0 = scene()["version"]

        loc = ok("locate", query="Новоселівка")
        self.assertTrue(loc["resolved"], loc)
        place = loc["candidates"][0]
        self.assertEqual(place["name"], "Новоселівка")
        self.assertTrue(place["ref"])

        circle = ok("shape", kind="circle", center="Новоселівка", radius_m=1500, name="зона")
        self.assertEqual(circle["type"], "Polygon")
        self.assertAlmostEqual(circle["area_km2"], 3.1416 * 1.5 ** 2, delta=0.15)
        self.assertIn("warnings", circle)
        self.assertIn("1500", circle["origin"])
        self.assertAlmostEqual(circle["centroid"][0], place["lon"], places=3)

        roads = ok("find", source="roads", within=circle["id"])
        self.assertEqual(roads["kind"], "layer")
        self.assertGreater(roads["count"], 0)
        self.assertGreater(roads["inside_km"], 0)
        self.assertLessEqual(len(roads["items"]), 20)
        item = roads["items"][0]
        self.assertTrue(item["ref"].startswith("roads#"))
        self.assertTrue(item["name"])
        self.assertNotIn("geom", item)

        near = ok("find", source="places", near=place["ref"], nearest=3)
        self.assertEqual(near["count"], 3)
        self.assertEqual(near["items"][0]["name"], "Новоселівка")
        self.assertGreater(near["items"][1]["distance_m"], 0)
        self.assertTrue(near["items"][1]["direction"])

        west = ok("derive", op="offset", of=place["ref"], bearing_deg=270, distance_m=3000)
        east = ok("derive", op="offset", of=place["ref"], bearing_deg=90, distance_m=3000)
        self.assertEqual(west["type"], "Point")
        line = ok("shape", kind="line", points=[west["id"], east["id"]], name="січна")
        self.assertAlmostEqual(line["length_km"], 6.0, delta=0.05)

        rel = ok("relate", a=line["id"], b=circle["id"])
        self.assertEqual(rel["relation"], "crosses")
        self.assertTrue(rel["intersects"])
        self.assertEqual((rel["a"], rel["b"]), (line["id"], circle["id"]))
        self.assertIn(line["id"], rel["text"])

        buf = ok("derive", op="buffer", of=line["id"], distance_m=200)
        self.assertEqual(buf["type"], "Polygon")
        self.assertAlmostEqual(buf["area_km2"], 6.0 * 0.4 + 3.1416 * 0.04, delta=0.1)
        self.assertIn("error", call("derive", op="buffer", of=line["id"]))

        inter = ok("combine", op="intersection", a=buf["id"], b=circle["id"])
        self.assertAlmostEqual(inter["area_km2"], 3.0 * 0.4, delta=0.1)
        far = ok("shape", kind="circle", center=west["id"], radius_m=100)
        self.assertEqual(ok("combine", op="intersection", a=far["id"], b=circle["id"]), {"empty": True})

        d = ok("describe", target=inter["id"])
        self.assertTrue(d["text"])
        self.assertIsInstance(d["facts"], dict)
        sc_text = ok("describe", target="scene")
        self.assertIn(circle["id"], sc_text["text"])

        sc = scene()
        self.assertGreater(sc["version"], v0)
        ids = [o["id"] for o in sc["objects"]]
        for o in (circle, west, east, line, buf, inter, far):
            self.assertIn(o["id"], ids)
        self.assertEqual({l["name"] for l in sc["layers"]}, {"roads", "water", "places"})

        fc = C.get("/api/geo/objects.geojson").json()
        self.assertEqual(fc["type"], "FeatureCollection")
        self.assertEqual(len(fc["features"]), len(ids))
        self.assertEqual({f["properties"]["id"] for f in fc["features"]}, set(ids))

        posted = C.post("/api/geo/objects", json={"geometry": {"type": "LineString", "coordinates": [[37.45, 48.80], [37.47, 48.82]]},
                                                  "name": "маршрут", "kind": "route", "origin": "тест"})
        self.assertEqual(posted.status_code, 200, posted.text)
        self.assertEqual(posted.json()["type"], "LineString")
        self.assertEqual(C.post("/api/geo/objects", json={"name": "x"}).status_code, 400)

        v1 = scene()["version"]
        self.assertEqual(C.delete(f"/api/geo/objects/{far['id']}").status_code, 200)
        self.assertEqual(C.delete(f"/api/geo/objects/{far['id']}").status_code, 404)
        self.assertGreater(scene()["version"], v1)
        self.assertNotIn(far["id"], [o["id"] for o in scene()["objects"]])

        self.assertEqual(C.post("/api/geo/clear").status_code, 200)
        sc = scene()
        self.assertEqual(sc["objects"], [])
        self.assertEqual(sc["views"], [])

    def test_errors(self):
        self.assertEqual(C.post("/api/geo/call/nope", json={}).status_code, 404)
        for out in (call("describe", target="pg999"), call("derive", op="centroid", of="pg999"), call("relate", a="pg999", b="ln998"),
                    call("shape", kind="circle", center=[37.46, 48.82]), call("shape", kind="line", points=[[37.46, 48.82]]),
                    call("shape", kind="circle", center=[48.82, 137.46], radius_m=10), call("find", source="nope", near=[37.46, 48.82]),
                    call("shape", kind="circle", bogus=1), call("load", path="/etc/hosts"), call("load", path="~/no-such-file.parquet")):
            self.assertIsInstance(out.get("error"), str, out)
            self.assertTrue(out["error"])

    def test_ambiguous_place(self):
        out = call("shape", kind="circle", center="Нов", radius_m=500)
        self.assertIn("error", out)
        self.assertGreaterEqual(len(out["candidates"]), 2, out)
        self.assertTrue(all(c["ref"] and "admin" in c for c in out["candidates"]))
        # ref обраного кандидата далі працює як місце
        self.assertEqual(ok("shape", kind="circle", center=out["candidates"][0]["ref"], radius_m=500)["type"], "Polygon")

    def test_locate_coordinates(self):
        one = ok("locate", query="48.8231, 37.4567")
        self.assertTrue(one["resolved"])
        c = one["candidates"][0]
        self.assertTrue(c["ref"].startswith("coord:"))
        self.assertAlmostEqual(c["lon"], 37.4567, places=4)
        self.assertEqual(c["admin"], "Донецька")
        gk = ok("locate", query="5410839 7387755")
        self.assertEqual(len(gk["candidates"]), 2, gk)
        self.assertFalse(gk["resolved"])
        self.assertTrue(gk["note"])
        self.assertTrue(ok("locate", query="5410839 7387755", crs="ucs2000")["resolved"])
        self.assertEqual(ok("locate", query="Зовсім Неіснуюче Місце")["candidates"], [])


class DatasetScenario(unittest.TestCase):
    def test_scenario(self):
        C.post("/api/geo/clear")
        card = ok("load", path=f"~/.cache/geo-tests-{os.getpid()}/pts.parquet")
        self.assertEqual((card["name"], card["rows"]), ("pts", 6000))
        self.assertIn("category", [c["name"] for c in card["columns"]])
        self.assertIn("pts", [d["name"] for d in scene()["datasets"]])

        zone = ok("shape", kind="circle", center=[37.46, 48.82], radius_m=2000)
        agg = ok("aggregate", source="pts", by=["category"], within=zone["id"])
        self.assertEqual(agg["columns"], ["category", "value"])
        self.assertEqual(sorted(r[0] for r in agg["rows"]), ["a", "b", "c"])
        self.assertEqual((agg["source"], agg["within"]), ("pts", zone["id"]))
        self.assertTrue(0 < agg["count"] < 6000)
        self.assertEqual(sum(r[1] for r in agg["rows"]), agg["count"])

        found = ok("find", source="pts", within=zone["id"])
        self.assertEqual(found["kind"], "dataset")
        self.assertEqual(found["count"], agg["count"])
        self.assertNotIn("sample", found)
        self.assertEqual(ok("find", source="pts", near=[37.46, 48.82], radius_m=2000)["count"], agg["count"])
        only_a = ok("find", source="pts", within=zone["id"], where=[{"column": "category", "op": "eq", "value": "a"}])
        self.assertEqual(only_a["count"], next(r[1] for r in agg["rows"] if r[0] == "a"))
        sampled = ok("find", source="pts", within=zone["id"], sample=3, columns=["category"])
        self.assertEqual(len(sampled["sample"]), 3)
        self.assertEqual(set(sampled["sample"][0]), {"category"})
        self.assertIn("error", call("find", source="pts", within="roads#0"))

        desc = ok("describe", target="pts")
        self.assertIn("6000", desc["text"])
        self.assertEqual(desc["facts"]["rows"], 6000)

        v0 = scene()["version"]
        shown = ok("show", targets=["pts", zone["id"]])
        self.assertEqual(shown["shown"], [zone["id"]])
        self.assertNotIn("url", shown)                     # адреса карти лише з GEO_MAP_URL
        view = shown["views"][0]
        self.assertEqual((view["dataset"], view["mode"], view["n"]), ("pts", "density", 6000))
        self.assertEqual(len(view["bounds"]), 4)
        self.assertTrue(view["url"].endswith(f"{view['id']}.png"))
        self.assertGreater(scene()["version"], v0)
        png = C.get(view["url"])
        self.assertEqual(png.status_code, 200)
        self.assertEqual(png.content[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(png.headers["cache-control"], "no-store")
        self.assertEqual(C.get(view["url"].replace(".png", ".geojson")).status_code, 404)

        grid = ok("show", targets=["pts"], mode="grid", cell_m=500, title="сітка")["views"][0]
        self.assertEqual((grid["mode"], grid["title"]), ("grid", "сітка"))
        self.assertGreater(grid["max"], 0)
        self.assertGreater(grid["cell_m"], 0)
        gj = C.get(grid["url"]).json()
        self.assertEqual(gj["features"][0]["geometry"]["type"], "Polygon")
        self.assertEqual(sum(f["properties"]["count"] for f in gj["features"]), 6000)
        self.assertIn("value", gj["features"][0]["properties"])

        pts = ok("show", targets=["pts"], within=zone["id"], columns=["category"])["views"][0]
        self.assertEqual((pts["mode"], pts["n"]), ("points", agg["count"]))
        gj = C.get(pts["url"]).json()
        self.assertEqual(len(gj["features"]), agg["count"])
        self.assertEqual(gj["features"][0]["geometry"]["type"], "Point")
        self.assertEqual(set(gj["features"][0]["properties"]), {"category", "t"})   # t — час рядка, секунди епохи

        self.assertEqual(C.delete(f"/api/geo/views/{pts['id']}").status_code, 200)
        self.assertEqual(C.get(pts["url"]).status_code, 404)
        self.assertIn("error", call("show", targets=["nope"]))

        for _ in range(22):
            ok("show", targets=["pts"], mode="grid", cell_m=1000)
        views = scene()["views"]
        self.assertEqual(len(views), 20)
        self.assertNotIn(view["id"], [v["id"] for v in views])
        self.assertEqual(C.get(view["url"]).status_code, 404)



class LoadDir(unittest.TestCase):
    def test_geo_load_dir_limits_load(self):
        from geo.service import GeoService
        inside, outside = os.path.join(TMP, "pts.parquet"), os.path.join(os.path.dirname(TMP), f"geo-outside-{os.getpid()}.parquet")
        shutil.copy(inside, outside)
        try:
            with mock.patch.dict(os.environ, {"GEO_LOAD_DIR": TMP}):
                s = GeoService()
                self.assertEqual(s.call("load", {"path": inside})["rows"], 6000)
                self.assertIn("теці даних сервера", s.call("load", {"path": outside})["error"])   # у домашній теці, але поза дозволеною
                self.assertIn("теці даних сервера", s.call("load", {"path": os.path.join(TMP, "..", os.path.basename(outside))})["error"])
        finally:
            os.remove(outside)


class McpTools(unittest.TestCase):
    def test_registered_without_network(self):
        with mock.patch.object(httpx, "post", side_effect=AssertionError("мережа під час імпорту")):
            M = mcp_tools.build()
        tools = {t.name: t for t in M._tool_manager.list_tools()}
        for name in mcp_tools.TOOL_NAMES:
            self.assertIn(name, tools)
            self.assertTrue(tools[name].description)
        self.assertEqual(len(mcp_tools.TOOL_NAMES), len(TOOLS))   # кожен інструмент сервісу має MCP-обгортку
        find_params = set(tools["geo_find"].parameters["properties"])
        self.assertFalse({"sample", "columns"} & find_params)
        self.assertIn("geo_locate", M.instructions)

    @mock.patch.dict(os.environ, {"GEO_API_URL": "http://127.0.0.1:1"})
    def test_call_drops_none_and_survives_no_server(self):
        resp = mock.Mock(json=lambda: {"ok": 1})
        with mock.patch.object(httpx, "post", return_value=resp) as p:
            self.assertEqual(mcp_tools.call("find", source="roads", within=None, limit=20), {"ok": 1})
        self.assertTrue(p.call_args.args[0].endswith("/api/geo/call/find"))
        self.assertEqual(p.call_args.kwargs["json"], {"source": "roads", "limit": 20})
        self.assertEqual(p.call_args.kwargs["timeout"], 60)
        with mock.patch.object(httpx, "post", side_effect=httpx.ConnectError("refused")):
            self.assertIn("не відповідає", mcp_tools.call("locate", query="x")["error"])
            self.assertIsNone(mcp_tools.register_object({"type": "Point", "coordinates": [37.4, 48.8]}))


if __name__ == "__main__":
    unittest.main()
