"""Відображення зміни (compare + show) і відхилень (outliers + show) на синтетичних наборах: район не потрібен."""
import json
import math
import shutil
import tempfile
import unittest

from unittest import mock

import duckdb

from geo import analysis
from geo.service import GeoService

LON0, LAT0 = 37.0, 48.05
TMP = S = LINE = LEFT = RIGHT = None
BEFORE = {"name": "до", "time_to": "2026-01-14"}
AFTER = {"name": "після", "time_from": "2026-01-15"}


def xy(x, y):
    """Метри від початку сцени → [lon, lat]."""
    return [LON0 + x / (111_320 * math.cos(math.radians(LAT0))), LAT0 + y / 111_320]


def load(name, sql):
    """Запит із колонками x, y (метри), ts → набір даних name."""
    k = 111_320 * math.cos(math.radians(LAT0))
    path = f"{TMP}/{name}.parquet"
    duckdb.connect().execute(f"copy (select {LON0} + x / {k} lon, {LAT0} + y / 111320.0 lat, ts from ({sql})) to '{path}' (format parquet)")
    S.tables.load(path, name=name)


def ok(tool, **params):
    out = S.call(tool, params)
    assert "error" not in out, (tool, params, out)
    return out


def bad(tool, **params):
    out = S.call(tool, params)
    assert out.get("code") == "bad_params", out
    return out["error"]


def body(view):
    return json.loads(S.view(view["id"])["body"])


def utc(s):
    """'2026-01-15 00:00' (UTC) → секунди епохи."""
    return duckdb.connect().execute(f"select epoch(timestamp '{s}')").fetchone()[0]


def setUpModule():
    global TMP, S, LINE, LEFT, RIGHT
    TMP = tempfile.mkdtemp(prefix="geo-change-")
    S = GeoService()
    LINE = ok("shape", kind="line", points=[xy(0, 0), xy(4990, 0)])["id"]   # ≈ 4999 м: 10 ділянок по 500 м, остання неповна
    LEFT, RIGHT = (ok("shape", kind="polygon", points=[xy(a, -200), xy(b, -200), xy(b, 200), xy(a, 200)])["id"]
                   for a, b in ((0, 2500), (2500, 5000)))
    # траса 5000 м: ділянки 0…7 по 500 м мають 10 рядків на добу 20 діб (до — 2026-01-05…14, після — 15…24);
    # ділянка 3 (1500 м) після — 40 на добу; ділянка 8 з'являється лише після; ділянка 9 порожня завжди
    load("chg", """select b * 500 + 250 x, 20 y, timestamp '2026-01-05 12:00' + to_days(d) ts
                   from range(9) r(b), range(20) q(d), range(40) w(i)
                   where i < case when b = 8 then (case when d >= 10 then 10 else 0 end) when b = 3 and d >= 10 then 40 else 10 end""")
    # 6 ділянок × 30 діб 2026-03-15…04-13 (київський час, полудень) по 20 рядків; сплески: ділянка 1000 м у добу переходу на
    # літній час 2026-03-29 (+200) і ділянка 2000 м 2026-04-05 (+60)
    load("spk", """select b * 500 + 250 x, 20 y, timestamp '2026-03-15 10:00' + to_days(d) ts
                   from range(6) r(b), range(30) q(d), range(220) w(i)
                   where i < 20 + case when b = 2 and d = 14 then 200 when b = 4 and d = 21 then 60 else 0 end""")
    # години довкола переходу на зимовий час у Києві (2026-10-25 01:00 UTC): 4 ділянки × 10 годин UTC по 30 рядків;
    # сплески на ділянці 500 м о 22:30 UTC (01:30 за літнім часом) і 03:30 UTC (05:30 за зимовим)
    load("hr", """select b * 500 + 250 x, 20 y, timestamp '2026-10-24 20:30' + to_hours(h) ts
                  from range(4) r(b), range(10) q(h), range(230) w(i) where i < 30 + case when b = 1 and h in (2, 7) then 200 else 0 end""")
    # 3 ділянки × 10 діб по 20 рядків і ще 100 рядків без часу на ділянці 0
    load("nul", """select b * 500 + 250 x, 20 y, case when d < 10 then timestamp '2026-03-15 10:00' + to_days(d) end ts
                   from range(3) r(b), range(11) q(d), range(100) w(i) where i < 20 or (d = 10 and b = 0)""")
    # рівний набір без відхилень
    load("flat", "select b * 500 + 250 x, 20 y, timestamp '2026-03-15 10:00' + to_days(d) ts from range(6) r(b), range(10) q(d), range(20) w(i)")


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def along(step=500):
    return {"key": "along", "of": LINE, "step_m": step, "max_offset_m": 200}


class ChangeView(unittest.TestCase):
    def test_along(self):
        n = len(S.scene()["views"])
        out = ok("compare", source="chg", groups=[BEFORE, AFTER], by=[along()], tz="Europe/Kyiv", show=True)
        v = out["view"]
        self.assertEqual((v["mode"], v["dataset"], v["ratio_kind"], v["groups"], v["alpha"]), ("change", "chg", "rate", ["до", "після"], 0.05))
        self.assertTrue(v["url"].endswith(f"/{v['id']}.geojson"))
        # вікно кожної вибірки — у поясі виклику: Київ узимку UTC+2; дата в time_to — до кінця цієї доби
        self.assertEqual(v["periods"], [[None, utc("2026-01-14 22:00")], [utc("2026-01-14 22:00"), None]])
        self.assertEqual(len(S.scene()["views"]), n + 1)
        self.assertEqual(S.scene()["views"][-1]["id"], v["id"])
        self.assertEqual(S.view(v["id"])["media"], "application/geo+json")
        recipe = S.view(v["id"])["recipe"]
        self.assertEqual({k: recipe[k] for k in ("name", "where", "zone", "time_from", "time_to", "tz")},
                         {"name": "chg", "where": None, "zone": None, "time_from": None, "time_to": None, "tz": "Europe/Kyiv"})
        feats = body(v)["features"]
        p = {f["properties"]["key"]: f["properties"] for f in feats}
        self.assertEqual(sorted(p), [i * 500.0 for i in range(10)])                    # усі ділянки, і порожня остання
        self.assertTrue(all(f["geometry"]["type"] == "Polygon" for f in feats))
        length = out["keys"]["meta"][out["keys"]["columns"][0]]["length_m"]
        self.assertEqual([(p[k]["from_m"], p[k]["to_m"]) for k in (0.0, 4500.0)], [(0.0, 500.0), (4500.0, length)])
        up = p[1500.0]
        self.assertTrue(up["significant"])
        self.assertAlmostEqual(up["ratio"], 4.0)
        self.assertAlmostEqual(up["log2"], 2.0)
        self.assertEqual((up["count"], up["ref_count"]), (400, 100))
        self.assertFalse(p[500.0]["significant"])
        self.assertAlmostEqual(p[500.0]["log2"], 0.0)
        new = p[4000.0]                                                                  # з нуля: відношення нескінченне
        self.assertEqual((new["ratio"], new["log2"], new["significant"], new["ref_count"]), (None, 3.0, True, 0))
        self.assertEqual(p[4500.0], {"key": 4500.0, "ratio": None, "log2": None, "q": None, "significant": False, "count": 0,
                                     "ref_count": 0, "from_m": 4500.0, "to_m": length})
        self.assertEqual((v["flagged"], v["n"]), (2, sum(g["total"] for g in out["groups"])))
        lon = [c[0] for f in feats for c in f["geometry"]["coordinates"][0]]
        self.assertAlmostEqual(v["bounds"][0], min(lon), places=5)
        self.assertAlmostEqual(v["bounds"][2], max(lon), places=5)

    def test_reference_goes_first_and_drop_is_clipped(self):
        out = ok("compare", source="chg", groups=[BEFORE, AFTER], by=along(), reference="після", show=True)
        v = out["view"]
        self.assertEqual(v["groups"], ["після", "до"])
        self.assertEqual(v["periods"], [[utc("2026-01-15 00:00"), None], [None, utc("2026-01-15 00:00")]])
        self.assertEqual([type(x) for p in v["periods"] for x in p if x is not None], [int, int])   # цілі секунди — int
        # periods — піввідкриті [від, до): time_to з годиною включно, тож «до» — наступна за ним мікросекунда
        cut = ok("compare", source="chg", by=along(), show=True, groups=[
            {"name": "до", "time_to": "2026-01-14T23:59:59"}, {"name": "після", "time_from": "2026-01-15T00:00:00"}])["view"]["periods"]
        self.assertEqual((round(cut[0][1] * 10 ** 6), cut[1]), (utc("2026-01-14 23:59:59") * 10 ** 6 + 1, [utc("2026-01-15 00:00"), None]))
        p = {f["properties"]["key"]: f["properties"] for f in body(v)["features"]}
        self.assertAlmostEqual(p[1500.0]["log2"], -2.0)
        self.assertEqual((p[4000.0]["ratio"], p[4000.0]["log2"]), (0.0, -3.0))            # було й не зафіксовано: край шкали

    def test_zone_and_share(self):
        out = ok("compare", source="chg", groups=[BEFORE, AFTER], by=[{"key": "zone", "of": [LEFT, RIGHT]}], exposure="none", show=True)
        v = out["view"]
        self.assertEqual((v["mode"], v["ratio_kind"], v["periods"][0]), ("change", "share", [None, utc("2026-01-15 00:00")]))
        feats = body(v)["features"]
        p = {f["properties"]["key"]: f["properties"] for f in feats}
        self.assertEqual(sorted(p), sorted([LEFT, RIGHT]))
        self.assertNotIn("from_m", p[LEFT])
        row = {r["key"]: r for r in out["rows"]}
        for z in (LEFT, RIGHT):
            self.assertAlmostEqual(p[z]["ratio"], row[z]["share_ratio"], places=3)
            self.assertAlmostEqual(p[z]["log2"], math.log2(p[z]["ratio"]))
            self.assertEqual((p[z]["count"], p[z]["q"]), (row[z]["count"], row[z]["q"]))
        # полігон зони — сам об'єкт сцени
        self.assertAlmostEqual(min(c[0] for c in feats[0]["geometry"]["coordinates"][0]), xy(0, 0)[0], places=5)

    def test_background_group_has_no_period(self):
        out = ok("compare", source="chg", within=LEFT, groups=[{"name": "тло", "background_step_m": 100}, {"name": "події"}],
                 by=[along(1000)], show=True)
        self.assertEqual((out["view"]["ratio_kind"], out["view"]["periods"]), ("share", [None, None]))
        self.assertEqual(S.view(out["view"]["id"])["recipe"]["zone"].geom_type, "Polygon")

    def test_errors(self):
        three = [BEFORE, AFTER, {"name": "усе"}]
        self.assertIn("рівно 2", bad("compare", source="chg", groups=three, by=[along()], show=True))
        for by in (None, ["time:day"], [along(), "time:day"], [{"key": "dist", "of": LINE, "bins_m": [100]}], [along(), along(1000)]):
            self.assertIn("along", bad("compare", source="chg", groups=[BEFORE, AFTER], by=by, show=True))
        n = len(S.scene()["views"])
        bad("compare", source="chg", groups=three, by=[along()], show=True)
        self.assertEqual(len(S.scene()["views"]), n)

    def test_without_show_nothing_changes(self):
        n, version = len(S.scene()["views"]), S.version
        q = dict(source="chg", groups=[BEFORE, AFTER], by=[along()], tz="Europe/Kyiv")
        plain, shown = ok("compare", **q), ok("compare", **q, show=True)
        self.assertNotIn("view", plain)
        self.assertEqual({k: v for k, v in shown.items() if k != "view"}, plain)
        self.assertEqual(len(S.scene()["views"]), n + 1)                                  # лише від виклику з show
        m = len(S.scene()["views"])
        q = dict(source="spk", rows=along(), cols="time:day", tz="Europe/Kyiv")
        plain, shown = ok("outliers", **q), ok("outliers", **q, show=True)
        self.assertNotIn("view", plain)
        self.assertEqual({k: v for k, v in shown.items() if k != "view"}, plain)
        self.assertEqual(len(S.scene()["views"]), m + 1)
        self.assertGreater(S.version, version)


class OutliersView(unittest.TestCase):
    def test_day_buckets_on_dst_day(self):
        out = ok("outliers", source="spk", rows=along(), cols="time:day", tz="Europe/Kyiv", show=True)
        v = out["view"]
        self.assertEqual((v["mode"], v["dataset"], v["tested"]), ("outliers", "spk", out["tested"]))
        feats = body(v)["features"]
        self.assertEqual(v["n"], len(feats))
        p = {(f["properties"]["row"], f["properties"]["col"][:10]): f["properties"] for f in feats}
        spike = p[(1000.0, "2026-03-29")]
        # доба переходу на літній час у Києві: 00:00 EET (22:00 UTC) … 00:00 EEST (21:00 UTC) — 23 години
        self.assertEqual((spike["t"], spike["t1"]), (utc("2026-03-28 22:00"), utc("2026-03-29 21:00")))
        self.assertEqual(spike["t1"] - spike["t"], 23 * 3600)
        self.assertEqual((spike["observed"], spike["from_m"], spike["to_m"]), (220, 1000.0, 1500.0))
        self.assertGreater(spike["ratio"], 3)
        self.assertEqual({k for k in spike}, {"row", "col", "t", "t1", "observed", "expected", "ratio", "z", "q", "from_m", "to_m"})
        other = p[(2000.0, "2026-04-05")]
        self.assertEqual(other["t1"] - other["t"], 24 * 3600)
        self.assertEqual(other["t"], utc("2026-04-04 21:00"))
        geom = next(f["geometry"] for f in feats if f["properties"]["row"] == 1000.0)
        self.assertEqual(geom["type"], "Polygon")
        lon = [c[0] for c in geom["coordinates"][0]]
        self.assertAlmostEqual(min(lon), xy(1000, 0)[0], places=3)
        self.assertAlmostEqual(max(lon), xy(1500, 0)[0], places=3)
        # позначки: по одній на кошик, за часом; сплеск — найсильніше відхилення свого кошика
        self.assertEqual(v["marks"], sorted(v["marks"]))
        self.assertEqual(len({(t, t1) for t, t1, _ in v["marks"]}), len(v["marks"]))
        self.assertEqual({(t, t1) for t, t1, _ in v["marks"]}, {(f["properties"]["t"], f["properties"]["t1"]) for f in feats})
        self.assertIn([spike["t"], spike["t1"], spike["ratio"]], v["marks"])
        self.assertEqual(S.scene()["views"][-1]["id"], v["id"])
        self.assertEqual(S.view(v["id"])["recipe"]["tz"], "Europe/Kyiv")

    def test_month_buckets_and_all_flagged_drawn(self):
        # місяць: березень у Києві починається взимку (UTC+2), закінчується влітку (UTC+3)
        q = dict(source="spk", rows=along(), cols="time:month", tz="Europe/Kyiv", min_expected=1, alpha=1.0, top=3, show=True)
        out = ok("outliers", **q)
        feats = body(out["view"])["features"]
        self.assertEqual(len(out["cells"]), 3)
        self.assertEqual((len(feats), out["view"]["n"]), (out["flagged"], 12))             # на карті всі знайдені, не лише top
        spans = {f["properties"]["col"][:7]: (f["properties"]["t"], f["properties"]["t1"]) for f in feats}
        self.assertEqual(spans, {"2026-03": (utc("2026-02-28 22:00"), utc("2026-03-31 21:00")),
                                 "2026-04": (utc("2026-03-31 21:00"), utc("2026-04-30 21:00"))})
        self.assertEqual([m[:2] for m in out["view"]["marks"]], [list(spans["2026-03"]), list(spans["2026-04"])])
        # ліміти карти: найсильніші клітини й кошики, примітка про решту
        with mock.patch.object(analysis, "_VIEW_CELLS", 5), mock.patch.object(analysis, "_VIEW_MARKS", 1):
            cut = ok("outliers", **q)
        self.assertEqual((cut["view"]["n"], len(cut["view"]["marks"])), (5, 1))
        self.assertTrue(any(x.startswith("На карті 5 з 12") for x in cut["notes"]), cut["notes"])
        z = [abs(f["properties"]["z"]) for f in body(cut["view"])["features"]]
        self.assertEqual(z, sorted((abs(f["properties"]["z"]) for f in feats), reverse=True)[:5])

    def test_week_buckets_by_zone(self):
        mid, rest = (ok("shape", kind="polygon", points=[xy(a, -200), xy(b, -200), xy(b, 200), xy(a, 200)])["id"]
                     for a, b in ((1000, 1500), (1500, 3000)))
        out = ok("outliers", source="spk", rows={"key": "zone", "of": [mid, rest]}, cols="time:week", show=True)
        pr = body(out["view"])["features"][0]["properties"]                               # тиждень — від понеділка; UTC
        self.assertEqual((pr["row"], pr["t"], pr["t1"]), (mid, utc("2026-03-23 00:00"), utc("2026-03-30 00:00")))
        self.assertNotIn("from_m", pr)
        self.assertGreater(pr["ratio"], 1)

    def test_hour_buckets_across_dst_change(self):
        out = ok("outliers", source="hr", rows=along(), cols="time:hour", tz="Europe/Kyiv", show=True)
        p = {f["properties"]["col"]: f["properties"] for f in body(out["view"])["features"] if f["properties"]["row"] == 500.0}
        summer, winter = p["2026-10-25T01:00:00"], p["2026-10-25T05:00:00"]
        self.assertEqual((summer["t"], summer["t1"]), (utc("2026-10-24 22:00"), utc("2026-10-24 23:00")))
        self.assertEqual((winter["t"], winter["t1"]), (utc("2026-10-25 03:00"), utc("2026-10-25 04:00")))
        self.assertEqual(out["view"]["marks"], sorted(out["view"]["marks"]))

    def test_cells_without_time_are_not_drawn(self):
        n = len(S.scene()["views"])
        out = ok("outliers", source="nul", rows=along(), cols="time:day", show=True)
        self.assertEqual([c["col"] for c in out["cells"]], [None] * 3)                    # відхилення лише серед рядків без часу
        self.assertIsNone(out["view"])
        self.assertTrue(any("відображення не створено" in x for x in out["notes"]), out["notes"])
        self.assertEqual(len(S.scene()["views"]), n)

    def test_nothing_flagged(self):
        n = len(S.scene()["views"])
        out = ok("outliers", source="flat", rows=along(), cols="time:day", show=True)
        self.assertEqual((out["flagged"], out["view"]), (0, None))
        self.assertTrue(any("відображення не створено" in x for x in out["notes"]), out["notes"])
        self.assertEqual(len(S.scene()["views"]), n)

    def test_errors(self):
        self.assertIn("along", bad("outliers", source="spk", rows="ts", cols="time:day", show=True))
        self.assertIn("along", bad("outliers", source="spk", rows={"key": "dist", "of": LINE, "bins_m": [100]}, cols="time:day", show=True))
        for cols in ("time:dow", "time:hourofday", along(1000)):
            self.assertIn("time:hour", bad("outliers", source="spk", rows=along(), cols=cols, show=True))


if __name__ == "__main__":
    unittest.main()
