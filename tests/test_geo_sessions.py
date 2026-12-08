"""Кілька агентів на одному сервері: коди помилок, сеанси, обмін геометрією (add / export), токен доступу."""
import asyncio
import base64
import os
import shutil
import tempfile
import unittest
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from shapely.geometry import Point

import geo.api as GA
from geo import access, mcp_server as M
from geo.service import MAX_SESSIONS, GeoService
from tests.region_fixture import BBOX, build_region

SQUARE = {"type": "Polygon", "coordinates": [[[37.0, 48.0], [37.01, 48.0], [37.01, 48.01], [37.0, 48.01], [37.0, 48.0]]]}


class ErrorCodes(unittest.TestCase):
    def test_codes(self):
        s = GeoService()
        s.store.add_layer("t", [(Point(37.0, 48.0), {"class": "forest"})])
        self.assertEqual(s.call("nope")["code"], "unknown_tool")
        self.assertEqual(s.call("shape", {"bogus": 1})["code"], "bad_params")
        self.assertEqual(s.call("shape", {"kind": "zigzag"})["code"], "bad_params")
        self.assertEqual(s.call("describe", {"target": "pg99"})["code"], "not_found")
        self.assertEqual(s.call("find", {"source": "нема", "near": [37.0, 48.0], "radius_m": 10})["code"], "not_found")
        with mock.patch.dict(os.environ, {"GEO_REGION_DIR": ""}):
            self.assertEqual(s.call("terrain", {"target": [37.0, 48.0]})["code"], "no_region")
        # невідоме українське слово в where — помилка зі словником, а не мовчазні 0 збігів
        bad = s.call("find", {"source": "t", "near": [37.0, 48.0], "radius_m": 100, "where": [{"column": "class", "value": "лісів"}]})
        self.assertEqual(bad["code"], "bad_params")
        self.assertIn("ліс", bad["error"])
        ok = s.call("find", {"source": "t", "near": [37.0, 48.0], "radius_m": 100, "where": [{"column": "class", "value": "ліс"}]})
        self.assertEqual(ok["count"], 1)

    def test_region_codes(self):
        tmp = tempfile.mkdtemp(prefix="geo-codes-")
        try:
            with mock.patch.dict(os.environ, {"GEO_REGION_DIR": build_region(os.path.join(tmp, "reg"), layers=["cover"])}):
                s = GeoService()
                self.assertEqual(s.call("terrain", {"target": [BBOX[2] + 1, BBOX[3] + 1]})["code"], "outside_region")
                self.assertEqual(s.call("route", {"a": [BBOX[0] + 0.01, BBOX[1] + 0.01], "b": [BBOX[0] + 0.02, BBOX[1] + 0.02]})["code"],
                                 "layer_missing")   # шару доріг у цьому районі немає
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class Sessions(unittest.TestCase):
    def test_scenes_are_separate(self):
        root = GeoService()
        a = root.call("shape", {"kind": "point", "points": [[37.0, 48.0]]}, session="a")["id"]
        b = root.call("shape", {"kind": "point", "points": [[37.1, 48.1]]}, session="b")["id"]
        self.assertEqual((a, b), ("pt1", "pt1"))   # id в кожного сеансу свої
        self.assertEqual(root.store.ids(), [])     # спільна сцена не зачеплена
        root.call("shape", {"kind": "circle", "center": [37.0, 48.0], "radius_m": 100}, session="a")
        self.assertEqual(root.call("remove", {"all": True}, session="b")["removed"], ["pt1"])
        self.assertEqual(root.session("a").store.ids(), ["pt1", "pg2"])
        self.assertEqual([x["tool"] for x in root.session("a").steps_after(0)], ["geo_shape", "geo_shape"])
        self.assertIs(root.session("a").gaz, root.gaz)       # довідник і набори даних — спільні
        self.assertIs(root.session("a").tables, root.tables)
        self.assertEqual(root.session("a").store.layers(), root.store.layers())
        self.assertEqual(root.call("info", session="bad id!")["code"], "bad_params")

    def test_oldest_session_is_evicted(self):
        root = GeoService()
        root.call("shape", {"kind": "point", "points": [[37.0, 48.0]]}, session="s0")
        for i in range(1, MAX_SESSIONS + 1):
            root.session(f"s{i}")
        self.assertEqual(len(root._sessions), MAX_SESSIONS)
        self.assertEqual(root.session("s0").store.ids(), [])   # витіснений сеанс починається з порожньої сцени


class Exchange(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="geo-exchange-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_export_then_add_elsewhere(self):
        root = GeoService()
        a = root.session("a")
        pg = a.call("add", {"geojson": SQUARE, "name": "квадрат"})["added"][0]
        out = a.call("export", {"targets": [pg["id"]]})
        self.assertEqual(out["count"], 1)
        back = root.call("add", {"geojson": out["geojson"]}, session="b")["added"][0]
        self.assertEqual(back["name"], "квадрат")
        self.assertAlmostEqual(back["area_km2"], pg["area_km2"], places=4)
        coll = root.call("add", {"geojson": {"type": "FeatureCollection", "features": [
            {"type": "Feature", "geometry": SQUARE, "properties": {"name": "x"}}, {"type": "Feature", "geometry": None}]}}, session="c")
        self.assertEqual(coll["code"], "bad_params")
        self.assertEqual(root.session("c").store.ids(), [])   # зіпсований об'єкт — нічого не додано
        self.assertEqual(root.call("add", {"geojson": {"type": "Point", "coordinates": [48.0, 237.0]}})["code"], "bad_params")
        self.assertEqual(a.call("export", {"targets": ["pg77"]})["code"], "not_found")

    def test_files_only_in_data_dir(self):
        s = GeoService()
        pg = s.call("add", {"geojson": SQUARE})["added"][0]["id"]
        self.assertIn("GEO_LOAD_DIR", s.call("export", {"targets": [pg], "path": "x.geojson"})["error"])   # без теки писати ніде
        with mock.patch.dict(os.environ, {"GEO_LOAD_DIR": self.dir}):
            self.assertEqual(s.call("export", {"targets": [pg], "path": "out/x.geojson"})["count"], 1)
            self.assertTrue(os.path.isfile(os.path.join(self.dir, "out", "x.geojson")))
            self.assertEqual(s.call("export", {"targets": [pg], "path": "../x.geojson"})["code"], "bad_params")
            self.assertEqual(s.call("export", {"targets": [pg], "path": "x.txt"})["code"], "bad_params")
            self.assertEqual(s.call("add", {"path": "out/x.geojson"})["count"], 1)
            self.assertEqual(s.call("add", {"path": "/etc/hosts"})["code"], "bad_params")

    def test_vertex_limit(self):
        s = GeoService()
        c = s.call("shape", {"kind": "circle", "center": [37.0, 48.0], "radius_m": 5000})["id"]
        many = [c] * 200
        self.assertIn("simplify_m", s.call("export", {"targets": many})["error"])
        self.assertEqual(s.call("export", {"targets": many, "simplify_m": 500})["count"], 200)


class Http(unittest.TestCase):
    def setUp(self):
        GA._SVC = None
        app = FastAPI()
        app.include_router(GA.router)
        self.c = TestClient(app)

    def tearDown(self):
        GA._SVC = None

    def test_session_param(self):
        r = self.c.post("/api/geo/call/add?session=a", json={"geojson": SQUARE}).json()
        self.assertEqual(r["count"], 1)
        self.assertEqual(len(self.c.get("/api/geo/scene?session=a").json()["objects"]), 1)
        self.assertEqual(self.c.get("/api/geo/scene").json()["objects"], [])
        self.assertEqual(self.c.get("/api/geo/scene?session=b").json()["objects"], [])
        self.assertEqual(self.c.get("/api/geo/scene?session=no%20way").status_code, 400)

    def test_token(self):
        with mock.patch.dict(os.environ, {"GEO_TOKEN": "s3cret-token"}):
            self.assertEqual(self.c.get("/api/geo/scene").status_code, 401)
            self.assertEqual(self.c.post("/api/geo/clear", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            self.assertEqual(self.c.get("/api/geo/scene", headers={"Authorization": "Bearer s3cret-token"}).status_code, 200)
            basic = base64.b64encode(b"any:s3cret-token").decode()
            self.assertEqual(self.c.get("/api/geo/scene", headers={"Authorization": f"Basic {basic}"}).status_code, 200)
            self.assertEqual(self.c.get("/api/geo/scene", headers={"Authorization": "Basic !!"}).status_code, 401)
        self.assertEqual(self.c.get("/api/geo/scene").status_code, 200)   # без GEO_TOKEN — відкрито, як і раніше

    def test_exposed_host_needs_token(self):
        with mock.patch.dict(os.environ, {"GEO_TOKEN": ""}):
            access.check_exposed("127.0.0.1")
            with self.assertRaises(SystemExit):
                access.check_exposed("0.0.0.0")
        with mock.patch.dict(os.environ, {"GEO_TOKEN": "t"}):
            access.check_exposed("0.0.0.0")


class Mcp(unittest.TestCase):
    def tearDown(self):
        M._SVC = None

    def test_tool_calls_use_bound_session(self):
        M._SVC = None
        tok = M._SESSION.set("mcp-1")
        try:
            r = M.call("add", geojson=SQUARE)
            self.assertEqual(r["count"], 1)
            self.assertIn("geometry", M.geometry(r["added"][0]["id"]))
        finally:
            M._SESSION.reset(tok)
        self.assertEqual(M.service().store.ids(), [])
        self.assertEqual(M.service().session("mcp-1").store.ids(), ["pg1"])
        with mock.patch.dict(os.environ, {"GEO_SESSION": "env"}):
            M.call("add", geojson=SQUARE)
        self.assertEqual(M.service().session("env").store.ids(), ["pg1"])
        names = {t.name for t in asyncio.run(M.build().list_tools())}
        self.assertTrue({"geo_add", "geo_export"} <= names)

    def test_guarded_rejects_without_token(self):
        async def app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        c = TestClient(M.guarded(app))
        with mock.patch.dict(os.environ, {"GEO_TOKEN": "s3cret-token"}):
            self.assertEqual(c.get("/mcp").status_code, 401)
            self.assertEqual(c.get("/mcp", headers={"Authorization": "Bearer s3cret-token"}).status_code, 200)


class Ask(unittest.TestCase):
    def tearDown(self):
        GA._SVC = None
        M._SVC = None

    def test_delegate_returns_answer_and_kept_objects(self):
        from geo import agent as G
        s = GeoService().session("x")

        def fake(svc, question, selected=None, **kw):
            svc.call("add", {"geojson": SQUARE})
            return {"answer": "квадрат (pg1)", "model": "m", "stop": "end_turn"}
        with mock.patch.object(G, "ask", side_effect=fake) as ask:
            out = G.delegate(s, "намалюй квадрат", session="x")
        self.assertEqual(out, {"answer": "квадрат (pg1)", "objects": ["pg1"], "model": "m"})
        self.assertEqual(ask.call_args.kwargs["session"], "x")
        with mock.patch.object(G, "has_credentials", return_value=False):
            self.assertEqual(G.delegate(s, "x")["code"], "no_model")

    def test_agent_never_sees_geo_ask(self):
        from geo import agent as G
        seen = {}

        def fake_openai(svc, question, selected, mcp, scene, before, skip, *rest):
            seen["skip"] = skip
            return {"answer": "ok"}
        with mock.patch.object(G, "_ask_openai", side_effect=fake_openai):
            G.ask(GeoService(), "x", llm={"kind": "openai", "model": "m", "key": "k", "base_url": "https://example.invalid"})
        self.assertIn("geo_ask", seen["skip"])
        self.assertNotIn("geo_ask", {t["name"] for t in G.tools(G.default_mcp(), seen["skip"])})

    def test_http_and_mcp_entries(self):
        from geo import agent as G
        app = FastAPI()
        app.include_router(GA.router)
        c = TestClient(app)
        with mock.patch.object(G, "delegate", return_value={"answer": "так", "objects": [], "model": "m"}) as d:
            self.assertEqual(c.post("/api/geo/ask?session=a", json={"question": "де ліс?"}).json()["answer"], "так")
            self.assertEqual((d.call_args.args[1], d.call_args.kwargs["session"]), ("де ліс?", "a"))
            self.assertIs(d.call_args.args[0], GA.service().session("a"))
            self.assertEqual(c.post("/api/geo/ask", json={"question": ""}).status_code, 400)
            self.assertEqual(c.post("/api/geo/ask", json={"question": "x", "selected": "pg1"}).status_code, 400)
            tok = M._SESSION.set("mcp-9")
            try:
                r = asyncio.run(M.build().call_tool("geo_ask", {"question": "що тут?"}))
            finally:
                M._SESSION.reset(tok)
            self.assertEqual(d.call_args.kwargs["session"], "mcp-9")
        self.assertFalse(r.is_error)


if __name__ == "__main__":
    unittest.main()
