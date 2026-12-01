"""Переносність геомодуля: geo не імпортує routing/demo; MCP працює в чистому процесі без сервера; відсутній шар — зрозуміла відмова."""
import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tests.region_fixture import build_region

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLIENT = r"""
import asyncio, json
from geo import mcp_server
m = mcp_server.build()
async def run():
    async def c(name, **args):
        r = await m.call_tool(name, args)
        return json.loads(r.content[0].text)
    out = {"tools": [t.name for t in await m.list_tools()], "info": await c("geo_info")}
    z = await c("geo_shape", kind="polygon", points=[[37.0, 48.0], [37.1, 48.0], [37.1, 48.1], [37.0, 48.1]])
    out["find"] = await c("geo_find", source="roads", within=z["id"])
    out["terrain"] = await c("geo_terrain", target=z["id"], aspects=["cover"])
    print(json.dumps(out, ensure_ascii=False))
asyncio.run(run())
"""


class Modularity(unittest.TestCase):
    def test_geo_does_not_import_routing_or_demo(self):
        bad = []
        for dirpath, _, files in os.walk(os.path.join(ROOT, "geo")):
            for f in files:
                if not f.endswith(".py"):
                    continue
                path = os.path.join(dirpath, f)
                with open(path, encoding="utf-8") as fh:
                    tree = ast.parse(fh.read())
                for node in ast.walk(tree):
                    names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                        [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
                    bad += [f"{os.path.relpath(path, ROOT)}: {n}" for n in names if n.split(".")[0] in ("routing", "demo")]
        self.assertEqual(bad, [])

    def test_mcp_in_clean_process_without_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build_region(os.path.join(tmp, "reg"))
            env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", tmp), "PYTHONPATH": ROOT, "GEO_REGION_DIR": root}
            p = subprocess.run([sys.executable, "-c", CLIENT], cwd=tmp, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        out = json.loads(p.stdout.strip().splitlines()[-1])
        self.assertTrue({"geo_info", "geo_find", "geo_terrain", "geo_select", "geo_visibility"} <= set(out["tools"]))
        self.assertFalse([t for t in out["tools"] if not t.startswith("geo_")])     # без routing
        self.assertEqual(out["info"]["region"]["name"], "test")
        self.assertEqual(out["find"]["count"], 4)                                    # дороги з Parquet району, не з демо-шару
        classes = {c["name"]: c["share"] for c in out["terrain"]["cover"]["classes"]}
        self.assertAlmostEqual(classes["ліс"], 0.5, delta=0.05)
        self.assertEqual(out["terrain"]["cover"]["sources"][0]["year"], "2021")

    def test_dem_only_region_refuses_soil(self):
        from geo.service import GeoService
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"GEO_REGION_DIR": build_region(tmp, layers=["dem"], name="demonly")}):
            s = GeoService()
            info = s.call("info")
            self.assertEqual([l["name"] for l in info["region"]["layers"]], ["dem"])
            t = s.call("terrain", {"target": [37.05, 48.05], "aspects": ["soil", "relief"]})
            self.assertIn("не підключено", t["soil"]["missing"])
            self.assertIn("soil_clay", t["soil"]["missing"])
            self.assertIn("elevation_m", t["relief"])
            self.assertEqual(set(s.call("terrain", {"target": [37.05, 48.05]})) - {"target", "type"}, {"relief"})
            self.assertIn("не підключено", s.call("select", {"within": s.call("shape", {"kind": "circle", "center": [37.05, 48.05],
                                                                                       "radius_m": 500})["id"], "cover": ["ліс"]})["error"])


if __name__ == "__main__":
    unittest.main()
