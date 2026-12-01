"""Стабільні ref шарів району, attrs у geo_find, where за будь-яким атрибутом і українськими словами, атрибути в geo_info."""
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

from geo.service import GeoService
from tests.region_fixture import BBOX, build_region

TMP = ENV = S = ZONE = None


def setUpModule():
    global TMP, ENV, S, ZONE
    TMP = tempfile.mkdtemp(prefix="geo-b2-find-")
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


BRIDGE = [{"column": "bridge", "op": "eq", "value": "yes"}]


class Find(unittest.TestCase):
    def test_stable_ref_and_attrs(self):
        bridge = ok("find", source="roads", within=ZONE, where=BRIDGE)
        self.assertEqual(bridge["count"], 1)
        it = bridge["items"][0]
        self.assertRegex(it["ref"], r"^roads:\d+$")
        self.assertEqual(it["attrs"], {"bridge": "yes"})
        # інший пошук (інший порядок і склад) — той самий ref для того самого об'єкта
        near = ok("find", source="roads", near=[37.05, 48.03], nearest=4)
        same = [x for x in near["items"] if x["attrs"].get("bridge") == "yes"]
        self.assertEqual([x["ref"] for x in same], [it["ref"]])
        asphalt = next(x for x in near["items"] if x["class"] == "tertiary")
        self.assertEqual(asphalt["attrs"], {"surface": "asphalt"})

    def test_ref_usable_in_other_tools(self):
        ref = ok("find", source="roads", within=ZONE, where=BRIDGE)["items"][0]["ref"]
        S._refs.clear()   # ref має працювати й без пам'яті попереднього пошуку
        river = ok("find", source="water", within=ZONE, where=[{"column": "class", "op": "eq", "value": "річка"}])["items"][0]["ref"]
        self.assertTrue(ok("relate", a=ref, b=river)["intersects"])
        buf = ok("derive", op="buffer", of=ref, distance_m=50)
        self.assertGreater(buf["area_km2"], 0)

    def test_ukrainian_words(self):
        def classes(source, word, op="eq"):
            return sorted(i["class"] for i in ok("find", source=source, within=ZONE,
                                                     where=[{"column": "class", "op": op, "value": word}])["items"])
        self.assertEqual(classes("water", "струмок"), ["stream"])
        self.assertEqual(classes("water", "Річка"), ["river"])
        self.assertEqual(classes("landuse", "ліс"), ["forest"])
        self.assertEqual(classes("roads", "міст"), ["track"])
        self.assertEqual(classes("roads", "міст", "ne"), ["tertiary", "track", "track"])
        self.assertEqual(classes("water", ["річка", "stream"], "in"), ["river", "stream"])
        self.assertEqual(classes("landuse", "забудов", "contains"), [])
        self.assertEqual(classes("water", "strea", "contains"), ["stream"])   # англійський клас — як раніше
        self.assertEqual(classes("water", "yes", "ne"), ["river", "stream"])
        inter = ok("find", source="water", within=ZONE, where=[{"column": "intermittent", "op": "eq", "value": "yes"}])
        self.assertEqual([i["class"] for i in inter["items"]], ["stream"])

    def test_info_attributes(self):
        t = time.perf_counter()
        layers = {l["name"]: l for l in ok("info")["region"]["layers"]}
        self.assertLess(time.perf_counter() - t, 1.0)
        self.assertEqual(layers["roads"]["attributes"]["class"], ["track", "tertiary"])
        self.assertEqual(layers["roads"]["attributes"]["bridge"], ["yes"])
        self.assertEqual(layers["water"]["attributes"]["intermittent"], ["yes"])
        self.assertNotIn("attributes", layers["dem"])


if __name__ == "__main__":
    unittest.main()
