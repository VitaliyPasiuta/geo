import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pyproj import Geod
from shapely.geometry import LineString, Point

from geo.describe import describe_geom
from geo.gazetteer import Gazetteer

ROOT = Path(__file__).resolve().parent.parent
HERE = (37.445, 48.822)
NOVOSELIVKA = (37.4655909, 48.8206024)


def sentences(text):
    return text.replace("н.п. ", "").count(". ") + 1


class GazetteerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gaz = Gazetteer()

    def test_exact_and_casefold(self):
        for q in ("Новоселівка", "новоселівка", " НОВОСЕЛІВКА "):
            top = self.gaz.search(q)[0]
            self.assertEqual((top["name"], top["kind"], top["admin"], top["score"]), ("Новоселівка", "village", "Донецька", 1.0))
            self.assertTrue(top["ref"].startswith("place:"))
            self.assertIsNone(top["distance_m"])

    def test_prefix_substring_fuzzy(self):
        self.assertEqual(self.gaz.search("Новосел")[0]["score"], 0.9)
        self.assertEqual(self.gaz.search("воселівк")[0]["score"], 0.8)
        fuzzy = self.gaz.search("Новоселвка")[0]
        self.assertEqual(fuzzy["name"], "Новоселівка")
        self.assertLess(fuzzy["score"], 0.8)
        self.assertEqual(self.gaz.search("zzzqqq"), [])
        self.assertEqual(self.gaz.search(""), [])

    def test_latin_and_cyrillic_spellings(self):
        self.assertEqual(self.gaz.search("Slovyansk")[0]["name"], "Slovyansk")
        self.assertEqual(self.gaz.search("Novoselivka")[0]["name"], "Новоселівка")
        refs = {tuple(c["ref"] for c in self.gaz.search(q)) for q in ("Слов'янськ", "Слов’янськ", "Словʼянськ", "Слов`янськ")}
        self.assertEqual(len(refs), 1)
        self.assertEqual(self.gaz.search("Слов'янськ")[0]["name"], "Slovyansk")

    def test_oblast_aliases(self):
        top = self.gaz.search("Харківська область")[0]
        self.assertEqual((top["name"], top["kind"], top["score"]), ("Харківська", "oblast", 1.0))
        kinds = {c["kind"] for c in self.gaz.search("Kharkiv") if c["score"] == 1.0}
        self.assertEqual(kinds, {"oblast", "settlement"})

    def test_ambiguity_and_near_ordering(self):
        same = [c for c in self.gaz.search("Олександрівка", limit=10) if c["score"] == 1.0]
        self.assertGreaterEqual(len(same), 3)
        self.assertGreater(len({c["admin"] for c in same}), 1)
        near = [c for c in self.gaz.search("Олександрівка", near=HERE, limit=10) if c["score"] == 1.0]
        self.assertEqual((near[0]["name"], near[0]["admin"], near[0]["direction"]), ("Олександрівка", "Донецька", "захід"))
        dists = [c["distance_m"] for c in near]
        self.assertEqual(dists, sorted(dists))
        far = self.gaz.search("Олександрівка", near=(32.0, 47.0))[0]
        self.assertNotEqual(far["ref"], near[0]["ref"])

    def test_nearest(self):
        hit = self.gaz.nearest(*HERE)[0]
        az, _, d = Geod(ellps="WGS84").inv(*NOVOSELIVKA, *HERE)
        self.assertEqual(hit["name"], "Новоселівка")
        self.assertAlmostEqual(hit["distance_m"], d, delta=0.1)
        self.assertEqual(hit["direction"], "захід")  # the point lies west of the place
        three = self.gaz.nearest(*HERE, k=3)
        self.assertEqual(len(three), 3)
        self.assertNotIn("oblast", {c["kind"] for c in three})
        self.assertEqual([c["distance_m"] for c in three], sorted(c["distance_m"] for c in three))

    def test_admin(self):
        self.assertEqual(self.gaz.admin_of(37.47, 48.82), "Донецька")
        self.assertIn(self.gaz.admin_of(30.52, 50.45), ("Київ", "Київська"))
        self.assertIsNone(self.gaz.admin_of(0.0, 0.0))
        fc = self.gaz.adm1_geojson()
        self.assertEqual(len(fc["features"]), 27)
        self.assertEqual(set(fc["features"][0]["properties"]), {"key", "name", "aliases"})

    def test_osm_only(self):
        with tempfile.TemporaryDirectory() as empty:
            gaz = Gazetteer(gaz_dir=empty)
            self.assertEqual(len(gaz.places), 6)
            self.assertEqual(gaz.search("Novoselivka")[0]["name"], "Новоселівка")
            self.assertIsNone(gaz.admin_of(37.47, 48.82))
            self.assertEqual(gaz.adm1_geojson()["features"], [])
            self.assertEqual(Gazetteer(osm_dir=empty, gaz_dir=empty).nearest(*HERE), [])

    def test_build_script_missing_source(self):
        run = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_gazetteer.py"), "/nonexistent-src"],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("не знайдено", run.stderr)


class DescribeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from geo.store import Store
        cls.gaz = Gazetteer()
        cls.store = Store()
        cls.roads = cls.store.load_geojson_layer("roads", str(ROOT / "data/osm/roads.geojson"))
        cls.store.load_geojson_layer("water", str(ROOT / "data/osm/water.geojson"))

    def test_point(self):
        out = describe_geom(Point(*HERE), name="НП-1", gazetteer=self.gaz, store=self.store)
        text, facts = out["text"], out["facts"]
        self.assertIn("48.82200, 37.44500", text)
        self.assertIn("UTM 37U", text)
        self.assertIn("від н.п. Новоселівка", text)
        self.assertIn("Донецька область", text)
        self.assertIn("«НП-1»", text)
        self.assertEqual(facts["nearest"]["name"], "Новоселівка")
        self.assertAlmostEqual(facts["nearest"]["distance_m"], 1520, delta=5)
        self.assertEqual(facts["admin"], "Донецька")
        self.assertTrue(2 <= sentences(text) <= 5, text)

    def test_line(self):
        from geo import ops
        line = LineString([HERE, ops.offset(*HERE, 90.0, 5000.0)])
        out = describe_geom(line, gazetteer=self.gaz, store=self.store)
        text, facts = out["text"], out["facts"]
        self.assertAlmostEqual(facts["length_m"], 5000, delta=5)
        self.assertIn("5.00 км", text)
        self.assertEqual(facts["direction"], "схід")
        self.assertIn("на схід", text)
        self.assertEqual(facts["start"]["nearest"]["name"], "Новоселівка")
        self.assertTrue(facts["end"]["nearest"]["name"])
        self.assertGreater(facts["layers"]["roads"]["count"], 0)
        self.assertNotIn("inside_m", facts["layers"]["roads"])
        self.assertTrue(2 <= sentences(text) <= 5, text)

    def test_circle(self):
        from geo import ops
        self.assertEqual(self.roads, 823)
        out = describe_geom(ops.circle(*HERE, 1500.0), gazetteer=self.gaz, store=self.store)
        text, facts = out["text"], out["facts"]
        self.assertAlmostEqual(facts["area_m2"], math.pi * 1500 ** 2, delta=0.01 * math.pi * 1500 ** 2)
        self.assertAlmostEqual(facts["width_m"], 3000, delta=30)
        self.assertAlmostEqual(facts["height_m"], 3000, delta=30)
        self.assertIn("км²", text)
        self.assertIn("Донецька область", text)
        self.assertIn("від н.п. Новоселівка", text)
        roads = facts["layers"]["roads"]
        self.assertGreater(roads["count"], 0)
        self.assertTrue(0 < roads["inside_m"] < 823 * 3000)
        self.assertIn("усередині", text)
        self.assertTrue(2 <= sentences(text) <= 5, text)

    def test_without_helpers_and_empty(self):
        out = describe_geom(Point(*HERE))
        self.assertIn("48.82200, 37.44500", out["text"])
        self.assertIsNone(out["facts"]["nearest"])
        self.assertTrue(describe_geom(Point())["facts"]["empty"])


if __name__ == "__main__":
    unittest.main()
