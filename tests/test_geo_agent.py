"""Журнал кроків геосервісу і набір інструментів агента (без звернення до моделі)."""
import json
import unittest
from mcp.server.mcpserver import MCPServer
from geo import agent as G
from geo.service import GeoService


class StepLogTest(unittest.TestCase):
    def test_calls_are_logged_with_source(self):
        s = GeoService()
        s.call("shape", {"kind": "circle", "center": [37.44, 48.82], "radius_m": 500}, src="ui")
        s.call("relate", {"a": "нема", "b": "нема"})
        first, second = s.steps_after(0)
        self.assertEqual((first["tool"], first["src"], first["result"]["id"]), ("geo_shape", "ui", "pg1"))
        self.assertEqual(second["src"], "mcp")
        self.assertIn("error", second["result"])            # помилки теж потрапляють у журнал
        self.assertEqual(s.scene()["step_n"], 2)
        self.assertEqual(s.steps_after(1), [second])


class GenericAgentTest(unittest.TestCase):
    def test_default_tools_are_geo_only(self):
        names = {t["name"] for t in G.tools(G.default_mcp())}
        self.assertTrue({"geo_info", "geo_terrain", "geo_select", "geo_features", "geo_visibility", "geo_sightline", "geo_profile"} <= names)
        self.assertEqual({n for n in names if not n.startswith("geo_")}, set())

    def test_run_routes_geo_to_service_and_others_to_mcp(self):
        s, m = GeoService(), MCPServer("t")

        @m.tool()
        def echo(x: int) -> dict:
            """Повертає x+1."""
            return {"y": x + 1}

        self.assertEqual(json.loads(G._run(s, m, "echo", {"x": 1})), {"y": 2})
        self.assertIn("error", json.loads(G._run(s, m, "nope", {})))
        self.assertIn("id", json.loads(G._run(s, m, "geo_shape", {"kind": "point", "points": [[37.44, 48.82]]})))
        self.assertEqual([(x["tool"], x["src"]) for x in s.steps_after(0)], [("echo", "agent"), ("nope", "agent"), ("geo_shape", "agent")])
        sc = G._scene(s, ["pt1"], {"terrain_bbox": [1, 2, 3, 4]})
        self.assertEqual((sc["selected"], sc["terrain_bbox"], sc["objects"][0]["id"]), (["pt1"], [1, 2, 3, 4], "pt1"))
        self.assertIn("region", sc)
        self.assertNotIn("tools", sc)


if __name__ == "__main__":
    unittest.main()


class AgentGuardTest(unittest.TestCase):
    def test_unknown_params_repair_and_repeats(self):
        from geo import agent as G
        mcp = G.default_mcp()
        G._seen.clear()
        bad, _, _ = G._guard(mcp, "geo_locate", {"query": "Ізюм", "bogus": 1})
        self.assertIn("bogus", bad["error"])
        self.assertIn("query", bad["error"])               # перелік правильних імен
        bad, fixed, notes = G._guard(mcp, "geo_locate", {"queryІзюм": "Ізюм"})   # злиті ім'я й значення
        self.assertIsNone(bad)
        self.assertEqual(fixed, {"query": "Ізюм"})
        self.assertTrue(notes)
        args = {"query": "Слов'янськ"}
        self.assertIsNone(G._guard(mcp, "geo_locate", args)[0])
        self.assertIsNone(G._guard(mcp, "geo_locate", args)[0])
        self.assertIn("уже був", G._guard(mcp, "geo_locate", args)[0]["error"])


class AgentProfileTest(unittest.TestCase):
    def test_switch_profile_resets_history(self):
        from geo import agent as G
        old = G._profile
        try:
            G._history.append({"role": "user", "content": "x"})
            st = G.set_profile("qwen")
            self.assertEqual(st["profile"], "qwen")
            self.assertEqual(G.model(), G.PROFILES["qwen"]["model"])
            self.assertEqual(G._history, [])
            self.assertEqual({p["id"] for p in st["profiles"]}, {"claude", "qwen"})
            with self.assertRaises(ValueError):
                G.set_profile("gpt")
        finally:
            G.set_profile(old)
