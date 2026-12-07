"""Журнал кроків геосервісу і набір інструментів агента (без звернення до моделі)."""
import copy
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock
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
        turn = G.Turn()
        bad, _, _ = G._guard(mcp, "geo_locate", {"query": "Ізюм", "bogus": 1}, turn)
        self.assertIn("bogus", bad["error"])
        self.assertIn("query", bad["error"])               # перелік правильних імен
        bad, fixed, notes = G._guard(mcp, "geo_locate", {"queryІзюм": "Ізюм"}, turn)   # злиті ім'я й значення
        self.assertIsNone(bad)
        self.assertEqual(fixed, {"query": "Ізюм"})
        self.assertTrue(notes)
        args = {"query": "Слов'янськ"}
        self.assertIsNone(G._guard(mcp, "geo_locate", args, turn)[0])
        self.assertIsNone(G._guard(mcp, "geo_locate", args, turn)[0])
        self.assertIn("уже був", G._guard(mcp, "geo_locate", args, turn)[0]["error"])
        self.assertIsNone(G._guard(mcp, "geo_locate", args, G.Turn())[0])   # інший запит — свій лічильник


class AgentProfileTest(unittest.TestCase):
    def test_switch_profile_resets_history(self):
        from geo import agent as G
        old = G._profile
        try:
            G._messages("", {"kind": "anthropic", "model": "m"}).append({"role": "user", "content": "x"})
            st = G.set_profile("qwen")
            self.assertEqual(st["profile"], "qwen")
            self.assertEqual(G.model(), G.PROFILES["qwen"]["model"])
            self.assertEqual(G._sessions, {})
            self.assertEqual({p["id"] for p in st["profiles"]}, {"claude", "qwen"})
            with self.assertRaises(ValueError):
                G.set_profile("gpt")
        finally:
            G.set_profile(old)


class OwnModelTest(unittest.TestCase):
    """Модель і ключ на один запит: ключ іде лише вибраному провайдеру, розмови сеансів окремі, у тексті помилки ключа немає."""
    KEY = "test-key-0123456789abcdef"
    LLM = {"kind": "openai", "base_url": "https://llm.example/v1/", "model": "m-1", "key": KEY}

    def setUp(self):
        G.reset()
        self.svc, self.sent = GeoService(), []

    def provider(self, *responses):
        """Підміна httpx.Client: записує запити й віддає заготовлені відповіді."""
        sent, queue = self.sent, list(responses)

        class Client:
            def __init__(self, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, url, headers=None, json=None):
                sent.append({"url": url, "headers": headers, "json": copy.deepcopy(json)})
                return queue.pop(0)
        return mock.patch("httpx.Client", Client)

    @staticmethod
    def said(text):
        return SimpleNamespace(status_code=200, text="", json=lambda: {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})

    def talk(self, i):
        return " ".join(m["content"] for m in self.sent[i]["json"]["messages"] if m["role"] != "system")

    def test_own_key_goes_only_to_the_chosen_provider(self):
        with self.provider(self.said("готово")), mock.patch.dict(os.environ, {"GEO_LLM_PROVIDER_ORDER": "x"}):
            out = G.ask(self.svc, "питання", llm=self.LLM, session="alice", rules="\nПравило споживача.")
        self.assertEqual((out["answer"], out["model"]), ("готово", "m-1"))
        req = self.sent[0]
        self.assertTrue(req["json"]["messages"][0]["content"].endswith("Правило споживача."))   # правила споживача — у системному промпті
        self.assertEqual((req["url"], req["headers"]), ("https://llm.example/v1/chat/completions", {"Authorization": "Bearer " + self.KEY}))
        self.assertEqual(req["json"]["model"], "m-1")
        self.assertFalse({"max_tokens", "temperature", "provider"} & set(req["json"]))   # налаштування профілю сервера сюди не йдуть
        kept = json.dumps([G._sessions, self.svc.steps_after(0), out], default=str, ensure_ascii=False)
        self.assertNotIn(self.KEY, kept)                                                  # ні в пам'яті, ні в журналі, ні у відповіді

    def test_sessions_do_not_mix_and_errors_hide_the_key(self):
        with self.provider(self.said("a1"), self.said("b1"), self.said("a2"), self.said("a3")):
            G.ask(self.svc, "перше від alice", llm=self.LLM, session="alice")
            G.ask(self.svc, "перше від bob", llm=self.LLM, session="bob")
            G.ask(self.svc, "друге від alice", llm=self.LLM, session="alice")
            G.ask(self.svc, "третє", llm={**self.LLM, "model": "m-2"}, session="alice")
        self.assertNotIn("alice", self.talk(1))                   # bob не бачить розмови alice
        self.assertIn("перше від alice", self.talk(2))            # alice продовжує свою
        self.assertNotIn("bob", self.talk(2))
        self.assertNotIn("перше від alice", self.talk(3))         # інша модель — розмова заново
        G.reset("alice")
        self.assertEqual(list(G._sessions), ["bob"])
        refused = SimpleNamespace(status_code=401, text=f"Incorrect API key provided: {self.KEY}. " + "x" * 400, json=dict)
        with self.provider(refused):
            out = G.ask(self.svc, "питання", llm=self.LLM, session="bob")
        self.assertIn("401", out["hint"])
        self.assertNotIn(self.KEY, json.dumps(out, ensure_ascii=False))
        self.assertEqual(len(G._sessions["bob"]["msgs"]), 3)      # невдалий хід не лишився: system, питання, відповідь

    def test_own_anthropic_key_and_model(self):
        seen = {}

        class Client:
            def __init__(self, api_key=None):
                seen["key"], self.messages = api_key, self

            def create(self, **kw):
                seen["model"] = kw["model"]
                return SimpleNamespace(content=[SimpleNamespace(type="text", text="ок")], stop_reason="end_turn")
        with mock.patch("anthropic.Anthropic", Client):
            out = G.ask(self.svc, "питання", llm={"kind": "anthropic", "model": "claude-opus-5-5", "key": self.KEY}, session="alice")
        self.assertEqual((out["answer"], seen), ("ок", {"key": self.KEY, "model": "claude-opus-5-5"}))
