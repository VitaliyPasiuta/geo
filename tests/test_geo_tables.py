import io
import json
import os
import tempfile
import time
import unittest

import duckdb
import numpy as np
import shapely
from PIL import Image
from pyproj import Geod
from shapely.geometry import Point, Polygon

from geo.tables import Tables

N = 20000
KINDS = np.array(["alpha", "beta", "gamma", "delta"])
ZONE = Polygon([(33.2, 47.1), (33.9, 47.05), (33.6, 47.45), (33.5, 47.2), (33.25, 47.4)])  # concave


class TablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        rng = np.random.default_rng(7)
        cls.lon, cls.lat = rng.uniform(33.0, 34.0, N), rng.uniform(47.0, 47.5, N)
        cls.sec = rng.integers(0, 10 * 86400, N)
        cls.k = rng.integers(0, 4, N)
        cls.qty = rng.integers(1, 100, N).astype(float)
        con = duckdb.connect()
        con.register("src", {"i": np.arange(N), "lon": cls.lon, "lat": cls.lat, "sec": cls.sec, "k": cls.k, "qty": cls.qty})
        base = ("'e' || i as uid, timestamp '2026-08-01' + to_seconds(sec) as \"timestamp\", "
                "['alpha','beta','gamma','delta'][k + 1] as kind, qty as quantity, 'n' || (i % 500) as note")
        cls.geo_path = os.path.join(cls.tmp.name, "Geo Points-1.parquet")
        cls.xy_path = os.path.join(cls.tmp.name, "xy.csv")
        cls.bad_path = os.path.join(cls.tmp.name, "nogeo.parquet")
        con.execute(f"""copy (select {base}, '{{"coordinates":[' || lon || ',' || lat || '],"type":"Point"}}' as geometry
                        from src order by i) to '{cls.geo_path}' (format parquet)""")
        con.execute(f"copy (select {base}, lon as longitude, lat as latitude from src order by i) to '{cls.xy_path}' (format csv)")
        con.execute(f"copy (select uid, quantity from (select {base} from src)) to '{cls.bad_path}' (format parquet)")
        cls.t = Tables()
        cls.card = cls.t.load(cls.geo_path, name="pts")
        cls.inside = shapely.contains_xy(ZONE, cls.lon, cls.lat)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_card(self):
        c = self.card
        json.dumps(c)
        self.assertEqual((c["name"], c["rows"], c["time_column"], c["warnings"]), ("pts", N, "timestamp", []))
        np.testing.assert_allclose(c["bbox"], [self.lon.min(), self.lat.min(), self.lon.max(), self.lat.max()])
        cols = {x["name"]: x for x in c["columns"]}
        self.assertEqual(list(cols), ["uid", "timestamp", "kind", "quantity", "note"])
        self.assertEqual({k: v["role"] for k, v in cols.items()},
                         {"uid": "id", "timestamp": "time", "kind": "category", "quantity": "measure", "note": "text"})
        lo = np.datetime64("2026-08-01") + np.timedelta64(int(self.sec.min()), "s")
        hi = np.datetime64("2026-08-01") + np.timedelta64(int(self.sec.max()), "s")
        self.assertEqual([np.datetime64(x) for x in c["time_range"]], [lo, hi])
        self.assertEqual(dict(cols["kind"]["top_values"]), {KINDS[i]: int((self.k == i).sum()) for i in range(4)})
        self.assertEqual((cols["quantity"]["min"], cols["quantity"]["max"], cols["kind"]["distinct"]), (self.qty.min(), self.qty.max(), 4))
        self.assertNotIn("top_values", cols["note"])
        self.assertEqual(self.t.names(), ["pts"])
        self.assertTrue(self.t.has("pts"))

    def test_default_name_is_sanitised(self):
        t = Tables()
        self.assertEqual(t.load(self.geo_path)["name"], "geo_points_1")

    def test_count_filters(self):
        t, k, q = self.t, self.k, self.qty
        self.assertEqual(t.count("pts"), N)
        self.assertEqual(t.count("pts", where=[{"column": "kind", "op": "eq", "value": "beta"}]), int((k == 1).sum()))
        self.assertEqual(t.count("pts", where=[{"column": "kind", "op": "ne", "value": "beta"}]), int((k != 1).sum()))
        self.assertEqual(t.count("pts", where=[{"column": "kind", "op": "in", "value": ["alpha", "delta"]},
                                               {"column": "quantity", "op": "between", "value": [10, 20]}]),
                         int((np.isin(k, [0, 3]) & (q >= 10) & (q <= 20)).sum()))
        self.assertEqual(t.count("pts", where=[{"column": "quantity", "op": "gt", "value": 90}]), int((q > 90).sum()))
        self.assertEqual(t.count("pts", where=[{"column": "kind", "op": "contains", "value": "MM"}]), int((k == 2).sum()))
        self.assertEqual(t.count("pts", time_from="2026-08-03T06:00:00", time_to="2026-08-05T00:00:00"),
                         int(((self.sec >= 2 * 86400 + 6 * 3600) & (self.sec <= 4 * 86400)).sum()))
        self.assertEqual(t.count("pts", time_from="2026-08-03", time_to="2026-08-04"),
                         int(((self.sec >= 2 * 86400) & (self.sec < 4 * 86400)).sum()))

    def test_zone_matches_brute_force(self):
        brute = sum(ZONE.contains(Point(x, y)) for x, y in zip(self.lon, self.lat))
        self.assertEqual(self.t.count("pts", zone=ZONE), brute)
        self.assertEqual(self.t.count("pts", zone=ZONE, where=[{"column": "kind", "op": "eq", "value": "alpha"}]),
                         int((self.inside & (self.k == 0)).sum()))
        self.assertEqual(self.t.count("pts", zone=Polygon([(10, 10), (11, 10), (11, 11)])), 0)

    def test_aggregate(self):
        r = self.t.aggregate("pts", ["kind"], measure="quantity", agg="sum")
        json.dumps(r)
        self.assertEqual((r["columns"], r["total_groups"], r["truncated"], r["count"]), (["kind", "value"], 4, False, N))
        self.assertEqual(dict(map(tuple, r["rows"])), {KINDS[i]: self.qty[self.k == i].sum() for i in range(4)})
        self.assertEqual([x[1] for x in r["rows"]], sorted((x[1] for x in r["rows"]), reverse=True))

        r = self.t.aggregate("pts", ["time:day"], zone=ZONE)
        days = np.bincount(self.sec[self.inside] // 86400, minlength=10)
        self.assertEqual(r["rows"], [[f"2026-08-{d + 1:02d}T00:00:00", int(days[d])] for d in range(10)])
        self.assertEqual(r["count"], int(self.inside.sum()))

        r = self.t.aggregate("pts", ["time:day", "kind"], limit=7)
        self.assertEqual((len(r["rows"]), r["total_groups"], r["truncated"], r["count"]), (7, 40, True, N))
        r = self.t.aggregate("pts", [], measure="quantity", agg="avg")
        self.assertAlmostEqual(r["rows"][0][0], self.qty.mean())

    def test_points(self):
        p = self.t.points("pts", limit=300, columns=["kind", "timestamp"])
        self.assertEqual(p["n_total"], N)
        self.assertTrue(250 <= len(p["lon"]) <= 300)
        self.assertEqual(len(p["rows"]), len(p["lon"]))
        self.assertEqual(set(p["rows"][0]), {"kind", "timestamp"})
        json.dumps(p["rows"])
        step = -(-N // 300)
        np.testing.assert_allclose(p["lon"], self.lon[::step])
        self.assertEqual([r["kind"] for r in p["rows"]], list(KINDS[self.k[::step]]))
        again = self.t.points("pts", limit=300)
        np.testing.assert_array_equal(p["lat"], again["lat"])
        self.assertEqual(again["rows"], [{}] * len(again["lon"]))

        z = self.t.points("pts", zone=ZONE, limit=10 ** 6)
        self.assertEqual((z["n_total"], len(z["lon"])), (int(self.inside.sum()), int(self.inside.sum())))
        self.assertTrue(shapely.contains_xy(ZONE, z["lon"], z["lat"]).all())

    def test_grid(self):
        g = self.t.grid("pts")
        self.assertIn(g["cell_m"], (100, 250, 500, 1000, 2500, 5000, 10000))
        self.assertTrue(0 < len(g["cells"]) <= 4000)
        self.assertEqual((sum(c["count"] for c in g["cells"]), g["n"]), (N, N))
        self.assertEqual(g["max"], max(c["value"] for c in g["cells"]))
        w, s, e, n = g["cells"][0]["bounds"]
        self.assertAlmostEqual((n - s) * 111_320, g["cell_m"], delta=1)
        self.assertAlmostEqual(Geod(ellps="WGS84").inv(w, s, e, s)[2], g["cell_m"], delta=g["cell_m"] * 0.01)
        smaller = self.t.grid("pts", max_cells=10 ** 6)
        self.assertLess(smaller["cell_m"], g["cell_m"])

        z = self.t.grid("pts", cell_m=5000, measure="quantity", agg="sum", zone=ZONE)
        self.assertEqual((z["cell_m"], z["n"]), (5000.0, int(self.inside.sum())))
        self.assertAlmostEqual(sum(c["value"] for c in z["cells"]), self.qty[self.inside].sum())
        self.assertEqual(self.t.grid("pts", zone=Polygon([(10, 10), (11, 10), (11, 11)]))["cells"], [])
        self.assertGreater(self.t.grid("pts", cell_m=10, max_cells=500)["cell_m"], 10)

    def test_density_png(self):
        d = self.t.density_png("pts", width=512)
        img = Image.open(io.BytesIO(d["png"]))
        a = np.asarray(img)
        self.assertEqual((img.mode, img.width, d["n"]), ("RGBA", 512, N))
        w, s, e, n = d["bounds"]
        self.assertAlmostEqual(img.height / img.width, (n - s) / ((e - w) * np.cos(np.radians((s + n) / 2))), delta=0.01)
        self.assertTrue(w < self.lon.min() and e > self.lon.max() and s < self.lat.min() and n > self.lat.max())
        self.assertGreater(int((a[..., 3] > 0).sum()), 0)
        # the busiest pixel must sit where the histogram of the source points says it is
        h = np.histogram2d(self.lat, self.lon, bins=[img.height, img.width], range=[[s, n], [w, e]])[0][::-1]
        np.testing.assert_array_equal(a[..., 3] > 0, h > 0)
        self.assertEqual(d["max"], int(h.max()))
        z = self.t.density_png("pts", zone=ZONE, width=256)
        self.assertEqual(z["n"], int(self.inside.sum()))
        self.assertEqual(self.t.density_png("pts", where=[{"column": "kind", "op": "eq", "value": "zzz"}])["n"], 0)

    def test_lonlat_csv_variant(self):
        t = Tables()
        c = t.load(self.xy_path)
        self.assertEqual((c["name"], c["rows"], c["time_column"]), ("xy", N, "timestamp"))
        np.testing.assert_allclose(c["bbox"], [self.lon.min(), self.lat.min(), self.lon.max(), self.lat.max()])
        self.assertIn("longitude", [x["name"] for x in c["columns"]])
        self.assertEqual(t.count("xy", zone=ZONE), int(self.inside.sum()))

    def test_other_geometry_types_and_wkb(self):
        con = duckdb.connect()
        p1 = os.path.join(self.tmp.name, "mixed.parquet")
        con.execute(f"""copy (select * from (values
            (1, '{{"type":"Point","coordinates":[33.5,47.2]}}'),
            (2, '{{"type":"LineString","coordinates":[[33.6,47.3],[33.7,47.4]]}}'),
            (3, '{{"type": "Polygon", "coordinates": [ [ [33.1, 47.1], [33.2, 47.1], [33.2, 47.2], [33.1, 47.1] ] ]}}'),
            (4, null)) v(id, geom)) to '{p1}' (format parquet)""")
        t = Tables()
        c = t.load(p1)
        self.assertEqual(c["bbox"], [33.1, 47.1, 33.6, 47.3])
        self.assertEqual(len(c["warnings"]), 2)
        self.assertEqual((t.count("mixed"), t.points("mixed")["n_total"]), (4, 3))

        p2 = os.path.join(self.tmp.name, "wkb.parquet")
        con.execute("create table w as select unnest(?) as geometry, 'a' as tag",
                    [[shapely.to_wkb(g) for g in (Point(33.5, 47.2), Polygon([(33, 47), (34, 47), (34, 48), (33, 48)]))]])
        con.execute(f"copy w to '{p2}' (format parquet)")
        c = t.load(p2)
        self.assertEqual((c["bbox"], len(c["warnings"])), ([33.5, 47.2, 33.5, 47.5], 1))

    def test_errors_are_ukrainian_value_errors(self):
        t = self.t
        bad = [
            lambda: t.count("pts", where=[{"column": 'kind" or 1=1 --', "op": "eq", "value": 1}]),
            lambda: t.count("pts", where=[{"column": "kind", "op": "like", "value": "a"}]),
            lambda: t.count("pts", where=[{"column": "quantity", "op": "gt", "value": "abc"}]),
            lambda: t.aggregate("pts", ["nope"]),
            lambda: t.aggregate("pts", ["time:year"]),
            lambda: t.aggregate("pts", ["kind"], agg="sum"),
            lambda: t.aggregate("pts", ["kind"], agg="median", measure="quantity"),
            lambda: t.points("pts", columns=["_rid"]),
            lambda: t.grid("pts", measure="nope", agg="sum"),
            lambda: t.count("nope"),
            lambda: t.card("nope"),
            lambda: t.load(os.path.join(self.tmp.name, "missing.parquet")),
            lambda: t.load(self.bad_path),
            lambda: t.load(self.geo_path, lon="nope", lat="quantity"),
        ]
        for i, f in enumerate(bad):
            with self.assertRaises(ValueError, msg=i) as cm:
                f()
            self.assertRegex(str(cm.exception), "[а-яіїє]", msg=i)
        self.assertFalse(t.has("nogeo"))
        self.assertEqual(t.count("pts"), N)



if __name__ == "__main__":
    unittest.main()
