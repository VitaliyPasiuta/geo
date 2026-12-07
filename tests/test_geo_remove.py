"""geo_remove і автоприбирання службових об'єктів агента (без моделі)."""
import os
import unittest
from unittest import mock

from shapely.geometry import Point

from geo import agent
from geo.service import GeoService


def _svc():
    s = GeoService()
    for by in ("ui", "agent", "agent", "mcp"):
        s.store.put(Point(37.5, 48.8), props={"by": by})
    s.views["v1"] = {"meta": {"id": "v1"}, "body": b"", "media": "image/png"}
    return s   # pt1 — користувача, pt2/pt3 — агента, pt4 — зовнішнього MCP


class RemoveTest(unittest.TestCase):
    def test_targets_named_user_object_and_view(self):
        s = _svc()
        r = s.call("remove", {"targets": ["pt1", "v1", "pt9"]})
        self.assertEqual(r, {"removed": ["pt1", "v1"], "kept_user": [], "not_found": ["pt9"]})
        self.assertEqual(s.store.ids(), ["pt2", "pt3", "pt4"])
        self.assertNotIn("v1", s.views)

    def test_keep_protects_user(self):
        s = _svc()
        r = s.call("remove", {"keep": ["pt3"]})
        self.assertEqual(r["removed"], ["pt2", "pt4"])
        self.assertEqual(r["kept_user"], ["pt1"])
        self.assertEqual(s.store.ids(), ["pt1", "pt3"])

    def test_all_protects_user(self):
        s = _svc()
        r = s.call("remove", {"all": True})
        self.assertEqual(r["removed"], ["pt2", "pt3", "pt4"])
        self.assertEqual(s.store.ids(), ["pt1"])
        self.assertIn("v1", s.views)   # відображення — лише за прямим id

    def test_exactly_one_mode(self):
        s = _svc()
        self.assertIn("рівно одне", s.call("remove", {})["error"])
        self.assertIn("рівно одне", s.call("remove", {"targets": ["pt2"], "all": True})["error"])
        self.assertEqual(len(s.store.ids()), 4)


class CleanupTest(unittest.TestCase):
    def test_cleanup_rules(self):
        s = GeoService()
        s.store.put(Point(37.5, 48.8), props={"by": "agent"})          # pt1 — з попереднього запиту
        before = set(s.store.ids())
        for by in ("ui", "agent", "agent", "agent", "agent"):           # pt2 користувача; pt3..pt6 агента
            s.store.put(Point(37.5, 48.8), props={"by": by})
        # pt3 названо як частину «pt3/2», pt4 показано, pt5 і pt6 — службові; pt30 у тексті не рятує pt3
        gone = agent.cleanup(s.store, before, "Найбільша ділянка (pt3/2), поруч pt30.", {"pt4"})
        self.assertEqual(gone, ["pt5", "pt6"])
        self.assertEqual(s.store.ids(), ["pt1", "pt2", "pt3", "pt4"])

    def test_finish_switch_and_aborted_turn(self):
        s = GeoService()
        turn = agent.Turn(s.store.ids())
        s.store.put(Point(37.5, 48.8), props={"by": "agent"})
        with mock.patch.dict(os.environ, {"GEO_AGENT_CLEANUP": "0"}):
            self.assertNotIn("cleaned", agent._finish(s, {"answer": "так", "stop": "end_turn"}, turn))
        self.assertNotIn("cleaned", agent._finish(s, {"answer": "зупинився", "stop": "tool_use"}, turn))
        self.assertEqual(agent._finish(s, {"answer": "так", "stop": "end_turn"}, turn)["cleaned"], ["pt1"])


if __name__ == "__main__":
    unittest.main()


class RemoveIncludeUserTest(unittest.TestCase):
    def test_include_user_on_explicit_request(self):
        from geo.service import GeoService
        s = GeoService()
        u = s.add_object({"type": "Point", "coordinates": [37.5, 48.8]})["id"]
        a = s.call("shape", {"kind": "point", "points": [[37.6, 48.8]]}, src="agent")["id"]
        r = s.call("remove", {"keep": [a]}, src="agent")
        self.assertIn(u, r["kept_user"])
        r = s.call("remove", {"keep": [a], "include_user": True}, src="agent")
        self.assertIn(u, r["removed"])
        self.assertTrue(s.store.has(a))
