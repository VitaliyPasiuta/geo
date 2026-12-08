import math
import os
import unittest

from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon

from geo import crs, ops
from geo.store import Store

LON, LAT = 37.47, 48.82
OSM = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "osm")


def metres(a, b):
    return ops.GEOD.inv(a[0], a[1], b[0], b[1])[2]


class OpsTest(unittest.TestCase):
    def test_circle_area(self):
        self.assertAlmostEqual(ops.area_m2(ops.circle(LON, LAT, 500)) / (math.pi * 500**2), 1, delta=0.005)

    def test_buffer_is_round_in_metres(self):
        w, s, e, n = ops.buffer_m(Point(LON, LAT), 1000).bounds
        ew, ns = metres((w, LAT), (e, LAT)) / 2, metres((LON, s), (LON, n)) / 2
        self.assertAlmostEqual(ew / ns, 1, delta=0.01)
        self.assertAlmostEqual(ns, 1000, delta=10)

    def test_sector_quarter(self):
        q = ops.sector(LON, LAT, 1000, 315, 45)
        self.assertAlmostEqual(ops.area_m2(q) / (math.pi * 1000**2 / 4), 1, delta=0.005)
        self.assertTrue(q.contains(Point(ops.offset(LON, LAT, 0, 900))))
        self.assertFalse(q.contains(Point(ops.offset(LON, LAT, 180, 100))))

    def test_measures(self):
        north = Point(ops.offset(LON, LAT, 0, 1000))
        self.assertAlmostEqual(ops.distance_m(Point(LON, LAT), north), 1000, delta=0.01)
        self.assertAlmostEqual(ops.bearing_deg(Point(LON, LAT), Point(ops.offset(LON, LAT, 225, 1000))), 225, delta=0.01)
        self.assertEqual([ops.heading_name(d) for d in (0, 44, 90, 200, 350)], ["північ", "північний схід", "схід", "південь", "північ"])
        self.assertAlmostEqual(ops.length_m(LineString([(LON, LAT), (north.x, north.y)])), 1000, delta=0.01)
        c = ops.circle(LON, LAT, 500)
        self.assertAlmostEqual(ops.length_m(c), 2 * math.pi * 500, delta=5)
        holed = Polygon(c.exterior.coords, [list(ops.circle(LON, LAT, 100).exterior.coords)])  # hole wound like the shell
        self.assertAlmostEqual(ops.area_m2(holed), ops.area_m2(c) - ops.area_m2(ops.circle(LON, LAT, 100)), delta=1)
        m = ops.measure(c)
        self.assertEqual((m["type"], m["vertices"], m["valid"]), ("Polygon", 65, True))
        self.assertAlmostEqual(m["centroid"][0], LON, places=5)

    def test_relate(self):
        c = ops.circle(LON, LAT, 500)
        r = ops.relate(Point(LON, LAT), c)
        self.assertEqual((r["relation"], r["intersects"], r["distance_m"], r["overlap"]), ("within", True, 0.0, None))
        chord = LineString([ops.offset(LON, LAT, 180, 2000), ops.offset(LON, LAT, 0, 2000)])
        r = ops.relate(chord, c)
        self.assertEqual(r["relation"], "crosses")
        self.assertAlmostEqual(r["overlap"]["length_m"], 1000, delta=2)
        self.assertAlmostEqual(r["overlap"]["share_of_a"], 0.25, delta=0.001)
        self.assertAlmostEqual(ops.relate(c, chord)["overlap"]["share_of_b"], 0.25, delta=0.001)

        far = ops.circle(*ops.offset(LON, LAT, 90, 3000), 500)
        r = ops.relate(c, far)
        self.assertEqual((r["relation"], r["intersects"], r["direction"]), ("disjoint", False, "схід"))
        self.assertAlmostEqual(r["distance_m"], 2000, delta=1)
        self.assertAlmostEqual(r["bearing_deg"], 90, delta=0.1)

        near = ops.circle(*ops.offset(LON, LAT, 90, 1000.5), 500)
        r = ops.relate(c, near)
        self.assertEqual((r["relation"], r["intersects"]), ("touches", False))
        self.assertLessEqual(r["distance_m"], 1.0)
        self.assertEqual(ops.relate(c, near, tolerance_m=0.1)["relation"], "disjoint")

        half = ops.circle(*ops.offset(LON, LAT, 90, 500), 500)
        r = ops.relate(c, half)
        self.assertEqual(r["relation"], "overlaps")
        self.assertAlmostEqual(r["overlap"]["share_of_a"], 0.391, delta=0.005)  # lens of two unit circles one radius apart
        self.assertAlmostEqual(r["overlap"]["share_of_a"], r["overlap"]["share_of_b"], delta=0.001)
        self.assertEqual(ops.relate(c, ops.circle(LON, LAT, 500))["relation"], "equals")

    def test_relate_inverse(self):
        small, big = ops.circle(LON, LAT, 100), ops.circle(LON, LAT, 500)
        pairs = [(small, big), (Point(LON, LAT), big), (LineString([(LON, LAT), ops.offset(LON, LAT, 0, 200)]), big)]
        for a, b in pairs:
            self.assertEqual((ops.relate(a, b)["relation"], ops.relate(b, a)["relation"]), ("within", "contains"))
        self.assertEqual(ops.relate(small, big)["overlap"]["share_of_a"], 1.0)

    def test_combine(self):
        a, b = ops.circle(LON, LAT, 500), ops.circle(*ops.offset(LON, LAT, 90, 500), 500)
        inter, union, diff = (ops.combine(op, a, b) for op in ("intersection", "union", "difference"))
        self.assertLessEqual(ops.area_m2(inter), min(ops.area_m2(a), ops.area_m2(b)))
        self.assertAlmostEqual(ops.area_m2(union), ops.area_m2(a) + ops.area_m2(b) - ops.area_m2(inter), delta=1)
        self.assertAlmostEqual(ops.area_m2(diff), ops.area_m2(a) - ops.area_m2(inter), delta=1)
        self.assertTrue(ops.combine("intersection", a, ops.circle(LON + 1, LAT, 500)).is_empty)
        with self.assertRaises(ValueError):
            ops.combine("xor", a, b)

    def test_densify(self):
        line = LineString([(37.0, 48.0), (38.0, 48.5), (38.001, 48.5)])
        d = ops.densify(line, 5000)
        self.assertEqual((d.coords[0], d.coords[-1]), (line.coords[0], line.coords[-1]))
        self.assertIn(line.coords[1], list(d.coords))
        seg = [metres(p, q) for p, q in zip(d.coords[:-1], d.coords[1:])]
        self.assertLessEqual(max(seg), 5000)
        self.assertAlmostEqual(seg[-1], metres(*line.coords[1:]), delta=0.001)  # short edge untouched
        self.assertAlmostEqual(ops.length_m(d), ops.length_m(line), delta=0.01)
        box = ops.densify(Polygon([(37, 48), (38, 48), (38, 49), (37, 49)]), 10000)
        self.assertEqual(box.geom_type, "Polygon")
        self.assertGreater(len(box.exterior.coords), 30)

    def test_validate(self):
        ok, warnings = ops.validate(ops.circle(LON, LAT, 500))
        self.assertEqual(warnings, [])
        bowtie = Polygon([(37, 48), (37.1, 48.1), (37.1, 48), (37, 48.1)])
        fixed, warnings = ops.validate(bowtie)
        self.assertTrue(fixed.is_valid)
        self.assertEqual(fixed.geom_type, "MultiPolygon")
        self.assertIn("самоперетин", warnings[0])


class CrsTest(unittest.TestCase):
    def one(self, text, crs_hint=None):
        cands = crs.parse_coords(text, crs_hint)
        self.assertEqual(len(cands), 1, cands)
        return cands[0]

    def test_decimal_pair_any_order(self):
        a, b = self.one("48,82; 37,47"), self.one("37.47, 48.82")
        self.assertEqual((a["lon"], a["lat"]), (b["lon"], b["lat"]))
        self.assertEqual((a["lon"], a["lat"], a["format"], a["source_crs"]), (37.47, 48.82, "dd", "WGS84"))
        for text in ("48,82,37,47", "lat 48.82 lon 37.47", "lon=37.47, lat=48.82", "ш. 48,82 д. 37,47", "48.82 пн.ш. 37.47 сх.д.", "X=37.47 Y=48.82"):
            c = self.one(text)
            self.assertEqual((c["lon"], c["lat"]), (37.47, 48.82), text)

    def test_outside_ukraine_is_ambiguous(self):
        self.assertEqual(len(crs.parse_coords("10.5 20.5")), 2)
        c = self.one("33.9S 151.2E")
        self.assertEqual((c["lat"], c["lon"]), (-33.9, 151.2))

    def test_dms(self):
        for text in ("48°49'12\"N 37°28'12\"E", "48°49′12″ пн.ш. 37°28′12″ сх.д.", "E37°28'12\" N48°49'12\"", "48°49.2'N, 37°28.2'E"):
            c = self.one(text)
            self.assertEqual(c["format"], "dms", text)
            self.assertAlmostEqual(c["lat"], 48.82, places=6)
            self.assertAlmostEqual(c["lon"], 37.47, places=6)

    def test_utm_round_trip(self):
        f = crs.format_coords(LON, LAT)
        self.assertEqual(f, {"dd": "48.82000, 37.47000", "dms": "48°49'12.00\"N 37°28'12.00\"E",
                             "utm": "37U 387691 5408575", "ucs2000": "X=5410839 Y=7387755"})
        c = self.one(f["utm"])
        self.assertEqual(c["format"], "utm")
        self.assertLess(metres((c["lon"], c["lat"]), (LON, LAT)), 1.0)
        self.assertLess(metres((self.one(f["dms"])["lon"], self.one(f["dms"])["lat"]), (LON, LAT)), 0.5)
        self.assertIsNone(crs.format_coords(2.35, 48.85)["ucs2000"])

    def test_gk_without_crs(self):
        for text in ("X=5410839 Y=7387755", "7387755 5410839", "5410838,7 7387754,9"):
            cands = crs.parse_coords(text)
            self.assertEqual([c["source_crs"] for c in cands], ["UCS-2000", "SK-42"], text)
            self.assertTrue(all(c["format"] == "gk" and "~5 м" in c["note"] for c in cands))
            self.assertLess(metres((cands[0]["lon"], cands[0]["lat"]), (LON, LAT)), 1.0)
            gap = metres((cands[0]["lon"], cands[0]["lat"]), (cands[1]["lon"], cands[1]["lat"]))
            self.assertTrue(3 < gap < 7, gap)
        self.assertEqual(self.one("X=5410839 Y=7387755", "sk42")["source_crs"], "SK-42")
        self.assertEqual(self.one("X=5410839 Y=7387755", "ucs2000")["source_crs"], "UCS-2000")
        # zone 5 with a northing-like easting: both X/Y readings survive, the labelled one ranks first
        both = crs.parse_coords("X=5410839 Y=5387755", "ucs2000")
        self.assertEqual(len(both), 2)
        self.assertGreater(both[0]["confidence"], both[1]["confidence"])
        self.assertAlmostEqual(both[0]["lat"], 48.82, delta=0.01)

    def test_mgrs(self):
        # Вашингтонський монумент — приклад зі стандарту USNG: 18S UJ 2348 0647 ≈ 38.8895° пн. ш., 77.0352° зх. д.
        for text in ("18S UJ 23480 06470", "18SUJ2348006470", "18S UJ 2348 0647"):
            c = crs.parse_coords(text)
            self.assertEqual(c[0]["format"], "mgrs", text)
            self.assertAlmostEqual(c[0]["lat"], 38.8895, delta=0.0006, msg=text)
            self.assertAlmostEqual(c[0]["lon"], -77.0352, delta=0.0006, msg=text)
        # туди й назад через UTM у різних зонах і смугах, обох півкулях
        from pyproj import Transformer
        for lon, lat in ((37.47, 48.82), (31.2, 46.1), (24.0, 49.8), (-58.4, -34.6), (151.2, -33.9), (10.7, 59.9)):
            zone = int((lon + 180) // 6) + 1
            epsg = (32600 if lat >= 0 else 32700) + zone
            e, n = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
            col = crs._MGRS_COLS[zone % 3][int(e // 100_000) - 1]
            row = crs._MGRS_ROWS[(int(n // 100_000) + (5 if zone % 2 == 0 else 0)) % 20]
            band = crs.UTM_BANDS[int((lat + 80) // 8)]
            c = crs.parse_coords(f"{zone}{band} {col}{row} {int(e % 100_000):05d} {int(n % 100_000):05d}")[0]
            self.assertAlmostEqual(c["lat"], lat, delta=2e-5)
            self.assertAlmostEqual(c["lon"], lon, delta=3e-5)
        with self.assertRaisesRegex(ValueError, "MGRS"):
            crs.parse_coords("37U DQ 1234 678")          # непарна кількість цифр
        with self.assertRaisesRegex(ValueError, "стовпця"):
            crs.parse_coords("37U SQ 12345 67890")       # літера S не з цієї зони

    def test_rejects(self):
        with self.assertRaises(ValueError):
            crs.parse_coords("48.82, 37.47", "epsg:3857")
        for text in ("Слов'янськ", "вул. Шевченка 12, 5", "48.82", "", "120.5 95.1"):
            self.assertEqual(crs.parse_coords(text), [], text)

    def test_grid_azimuth(self):
        # direct check: grid bearing of a short segment in the GK plane vs its geodesic azimuth
        lon2, lat2 = ops.offset(LON, LAT, 60, 2000)
        (e1, e2), (n1, n2) = Transformer.from_crs(4326, 5565, always_xy=True).transform([LON, lon2], [LAT, lat2])
        grid = math.degrees(math.atan2(e2 - e1, n2 - n1)) % 360
        self.assertAlmostEqual(crs.grid_convergence_deg(LON, LAT), -1.15, delta=0.01)
        self.assertAlmostEqual(grid - 60, 1.15, delta=0.02)
        self.assertAlmostEqual(crs.to_true_azimuth(grid, "grid", lon=LON, lat=LAT), 60, delta=0.02)
        self.assertAlmostEqual(crs.to_true_azimuth(1500, "true", "mil6000"), 90)
        self.assertAlmostEqual(crs.to_true_azimuth(355, "magnetic", declination_deg=8.5), 3.5)
        with self.assertRaises(ValueError):
            crs.to_true_azimuth(10, "magnetic")
        with self.assertRaises(ValueError):
            crs.to_true_azimuth(10, "grid")


class StoreTest(unittest.TestCase):
    def test_objects(self):
        s = Store()
        pt = s.put(Point(LON, LAT), name="КСП")
        ln = s.put(LineString([(LON, LAT), ops.offset(LON, LAT, 0, 1000)]))
        pg = s.put(ops.circle(LON, LAT, 500), kind="zone", origin="test")
        self.assertEqual((s.ids(), s.version), (["pt1", "ln2", "pg3"], 3))
        self.assertEqual(len({pt.color, ln.color, pg.color}), 3)

        sm = s.summary("pg3")
        self.assertEqual(set(sm), {"id", "type", "kind", "name", "origin", "area_km2", "length_km", "bbox", "centroid", "vertices", "shown", "color"})
        self.assertAlmostEqual(sm["area_km2"], math.pi * 0.25, delta=0.005)
        self.assertEqual((sm["type"], sm["kind"], sm["origin"], sm["shown"]), ("Polygon", "zone", "test", True))
        self.assertEqual((s.summary("pt1")["area_km2"], s.summary("pt1")["length_km"], s.summary("ln2")["area_km2"]), (None, None, None))
        self.assertAlmostEqual(s.summary("ln2")["length_km"], 1.0, delta=0.001)

        f = s.feature("ln2")
        self.assertEqual((f["type"], f["geometry"]["type"], f["properties"]["id"]), ("Feature", "LineString", "ln2"))

        s.put(Point(LON, LAT + 0.01), id="pt1", shown=False)  # explicit id overwrites, colour stays
        self.assertEqual((s.ids(), s.version, s.get("pt1").color), (["pt1", "ln2", "pg3"], 4, pt.color))
        self.assertEqual([x["id"] for x in s.feature_collection()["features"]], ["ln2", "pg3"])
        self.assertEqual(len(s.feature_collection(shown_only=False)["features"]), 3)
        self.assertEqual(len(s.feature_collection(ids=["pg3"])["features"]), 1)

        bowtie = s.put(Polygon([(37, 48), (37.1, 48.1), (37.1, 48), (37, 48.1)]))
        self.assertTrue(bowtie.geom.is_valid)
        self.assertEqual(bowtie.id, "pg4")

        s.delete("ln2")
        self.assertFalse(s.has("ln2"))
        with self.assertRaisesRegex(KeyError, "ln2 не знайдено; відомі: pt1, pg3, pg4"):
            s.get("ln2")
        with self.assertRaises(ValueError):
            s.put(Polygon())
        v = s.version
        s.clear()
        self.assertEqual((s.ids(), s.version), ([], v + 1))
        self.assertEqual(s.put(Point(LON, LAT)).id, "pt5")

    def test_layers(self):
        s = Store()
        self.assertEqual(s.load_geojson_layer("nothing", os.path.join(OSM, "missing.geojson")), 0)
        self.assertEqual(s.load_geojson_layer("roads", os.path.join(OSM, "roads.geojson")), 823)
        self.assertEqual(s.load_geojson_layer("water", os.path.join(OSM, "water.geojson")), 252)
        self.assertEqual(s.layers(), [{"name": "roads", "count": 823}, {"name": "water", "count": 252}])
        with self.assertRaises(KeyError):
            s.query_layer("rails")

        here = Point(LON, LAT)
        zone = ops.circle(LON, LAT, 1500)
        for layer in ("roads", "water"):
            geoms = [h["geom"] for h in s.query_layer(layer)]
            brute = sorted((ops.distance_m(here, g), i) for i, g in enumerate(geoms))

            hits = s.query_layer(layer, geom=zone)
            self.assertEqual({h["index"] for h in hits}, {i for i, g in enumerate(geoms) if g.intersects(zone)})
            self.assertTrue(all(h["distance_m"] == 0 and isinstance(h["props"], dict) for h in hits))

            hits = s.query_layer(layer, geom=here, radius_m=1500)
            self.assertEqual({h["index"] for h in hits}, {i for d, i in brute if d <= 1500})
            self.assertEqual([h["distance_m"] for h in hits], sorted(h["distance_m"] for h in hits))
            for h in hits:
                self.assertAlmostEqual(h["distance_m"], ops.distance_m(here, h["geom"]), delta=0.5)

            hits = s.query_layer(layer, geom=here, k=5)
            self.assertEqual([h["index"] for h in hits], [i for _, i in brute[:5]])
            self.assertAlmostEqual(hits[0]["distance_m"], brute[0][0], delta=0.5)
        self.assertGreater(len(s.query_layer("roads", geom=zone)), 0)
        self.assertEqual(len(s.query_layer("roads", geom=Point(30.0, 50.0), k=3)), 3)  # far outside the layer extent


if __name__ == "__main__":
    unittest.main()
