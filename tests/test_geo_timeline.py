"""Шкала часу сцени: вибір кроку, спільні кошики, місцева північ і перехід на літній час, прогалина проти нуля, HTTP."""
import datetime as dt
import json
import os
import tempfile
import unittest

import duckdb
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

import geo.api as GA
from geo.service import GeoService, NotFound
from geo.tables import Tables

KYIV = "Europe/Kyiv"


def ep(*a) -> int:
    return int(dt.datetime(*a, tzinfo=dt.timezone.utc).timestamp())


def write(path, **cols):
    """Файл parquet із масивів; t — секунди епохи UTC, у файлі це час без поясу."""
    con = duckdb.connect()
    con.register("src", cols)
    con.execute(f"copy (select * replace (make_timestamp(cast(t as bigint) * 1000000) as t) from src) to '{path}' (format parquet)")


def direct(ts, tl):
    """Кількість позначок часу в кожному кошику шкали — пораховано напряму."""
    e = np.array(tl["t"] + [tl["end"]])
    return [int(((ts >= a) & (ts < b)).sum()) for a, b in zip(e[:-1], e[1:])]


class Timeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        p = lambda n: os.path.join(cls.tmp.name, n)
        # ev: кожні 10 хв від 25 березня до 3 квітня 2026 (UTC), без доби 27 березня; тип b — лише до полудня UTC
        i = np.arange(1440)
        t = ep(2026, 3, 25) + i * 600
        keep = (t < ep(2026, 3, 27)) | (t >= ep(2026, 3, 28))
        cls.ev, cls.i = t[keep], i[keep]
        write(p("ev.parquet"), t=cls.ev, typ=np.where(cls.ev % 86400 < 43200, "b", "a"), lon=37.0 + (cls.i % 10) * 0.01,
              lat=48.0 + (cls.i % 7) * 0.01)
        cls.oct = ep(2026, 10, 23) + np.arange(120) * 3600                    # щогодини, 23–27 жовтня
        write(p("oct.parquet"), t=cls.oct, lon=np.full(120, 37.0), lat=np.full(120, 48.0))
        cls.yr = ep(2026, 1, 1, 12) + np.arange(365) * 86400                  # щодня опівдні UTC, увесь 2026 рік
        write(p("yr.parquet"), t=cls.yr, lon=np.full(365, 37.0), lat=np.full(365, 48.0))
        duckdb.connect().execute(f"""copy (select 37.0 lon, 48.0 lat, date '2026-05-01' + cast(d // 2 as integer) as day
                                     from range(40) r(d)) to '{p("days.parquet")}' (format parquet)""")
        duckdb.connect().execute(f"copy (select 37.0 lon, 48.0 lat, 'x' kind) to '{p('plain.parquet')}' (format parquet)")
        cls.root = GeoService()
        for n in ("ev", "oct", "yr", "days", "plain"):
            cls.root.tables.load(p(f"{n}.parquet"), name=n)
        cls.n = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        Timeline.n += 1
        self.s = self.root.session(f"t{Timeline.n}")       # чиста сцена над тими самими наборами

    def show(self, **params):
        r = self.s.call("show", {"targets": "ev", **params})
        self.assertNotIn("error", r)
        return r["views"][0]["id"]

    def test_step_is_the_smallest_that_fits_bins(self):
        for bins, step, n in ((240, 3600, 240), (239, 10800, 80), (2000, 900, 960), (10, 86400, 10), (1, 86400, 10), (10 ** 9, 900, 960)):
            tl = self.s.timeline(sources=["ev"], bins=bins)
            self.assertEqual((tl["step_s"], len(tl["t"])), (step, n), bins)

    def test_edges_counts_and_gap(self):
        tl = self.s.timeline(sources=["ev"])
        self.assertEqual(tl["t"], [ep(2026, 3, 25) + k * 3600 for k in range(240)])
        self.assertEqual((tl["end"], tl["tz"]), (ep(2026, 4, 4), "UTC"))
        s, = tl["series"]
        self.assertEqual({k: s[k] for k in ("source", "views", "title", "column", "total", "window")},
                         {"source": "ev", "views": [], "title": "ev", "column": "t", "total": 1296, "window": [None, None]})
        self.assertEqual(s["count"], direct(self.ev, tl))
        self.assertEqual(s["covered"], [0 if 48 <= k < 72 else 1 for k in range(240)])      # 27 березня даних немає
        self.assertEqual(tl["skipped"], [])

    def test_covered_tells_a_gap_from_a_real_zero(self):
        v = self.show(where=[{"column": "typ", "op": "eq", "value": "b"}])
        s, = self.s.timeline(views=[v])["series"]
        self.assertEqual((s["views"], s["total"]), ([v], 648))
        self.assertEqual([(s["count"][k], s["covered"][k]) for k in (3, 13, 51)], [(6, 1), (0, 1), (0, 0)])   # є; нуль за фільтром; прогалина

    def test_view_window_is_reported_not_applied(self):
        v = self.show(time_from="2026-03-26", time_to="2026-03-26")
        self.assertEqual(self.s.views[v]["meta"]["n"], 144)
        s, = self.s.timeline(views=[v])["series"]
        self.assertEqual((s["total"], s["window"]), (1296, [ep(2026, 3, 26), ep(2026, 3, 27)]))

    def test_days_start_at_local_midnight_across_dst(self):
        tl = self.s.timeline(sources=["ev"], tz=KYIV, bins=20)
        # до 29 березня Київ — UTC+2 (північ о 22:00 UTC), далі UTC+3 (о 21:00 UTC): доба 29 березня має 23 години
        want = [ep(2026, 3, d, 22) for d in range(24, 29)] + [ep(2026, 3, d, 21) for d in range(29, 32)] + [ep(2026, 4, d, 21) for d in (1, 2, 3)]
        self.assertEqual((tl["step_s"], tl["t"], tl["end"]), (86400, want, ep(2026, 4, 4, 21)))
        self.assertEqual(tl["t"][5] - tl["t"][4], 23 * 3600)
        self.assertEqual(tl["series"][0]["count"], direct(self.ev, tl))
        self.assertEqual(tl["series"][0]["count"][4], 138)                 # 23 години по 6 рядків
        tl = self.s.timeline(sources=["oct"], tz=KYIV, bins=10)
        want = [ep(2026, 10, d, 21) for d in (22, 23, 24)] + [ep(2026, 10, d, 22) for d in (25, 26, 27)]
        self.assertEqual((tl["step_s"], tl["t"], tl["end"]), (86400, want, ep(2026, 10, 28, 22)))
        self.assertEqual(tl["series"][0]["count"], [21, 24, 25, 24, 24, 2])   # 25 жовтня — 25 годин
        utc = self.s.timeline(sources=["oct"], bins=10)
        self.assertEqual((utc["t"], utc["series"][0]["count"]), ([ep(2026, 10, d) for d in range(23, 28)], [24] * 5))

    def test_short_buckets_start_at_local_midnight(self):
        # три години в Києві: межі 00, 03, 06… за місцевим годинником, тож місцева доба — ціле число кошиків
        tl = self.s.timeline(sources=["ev"], tz=KYIV, bins=100)
        e = tl["t"] + [tl["end"]]
        wall = [dt.datetime.fromtimestamp(x, dt.timezone.utc) + dt.timedelta(hours=2 if x < ep(2026, 3, 29, 1) else 3) for x in e]
        # єдина межа не на третій годині — 03:00 29 березня: такої години на годиннику немає, вона стає на 04:00
        self.assertEqual((tl["step_s"], [x for x, w in zip(e, wall) if w.hour % 3 or w.minute]), (10800, [ep(2026, 3, 29, 1)]))
        self.assertEqual((e[0], e[-1]), (ep(2026, 3, 24, 22), ep(2026, 4, 4)))            # 25 березня 00:00 і 4 квітня 03:00 у Києві
        self.assertTrue(all(ep(2026, 3, d, 22) in e for d in range(24, 29)) and ep(2026, 3, 29, 21) in e)   # кожна місцева північ — межа
        self.assertEqual([b - a for a, b in zip(e[:-1], e[1:]) if b - a != 10800], [7200])   # кошик 04–06 тієї доби — дві години
        self.assertEqual(tl["series"][0]["count"], direct(self.ev, tl))
        self.assertEqual(sum(tl["series"][0]["count"]), 1296)

    def test_repeated_local_midnight_keeps_the_first_row(self):
        # Гавана, 2 листопада 2025: годинник о 01:00 переведено на 00:00, і перший рядок — з першого проходу цієї години
        path = os.path.join(self.tmp.name, "hav.parquet")
        write(path, t=np.array([ep(2025, 11, 2, 4, 30), ep(2025, 11, 5, 12)]), lon=np.full(2, 37.0), lat=np.full(2, 48.0))
        tb = Tables()
        tb.load(path, name="hav")
        tl = tb.timeline([("hav", None, None)], "America/Havana", 10)
        self.assertEqual((tl["step_s"], tl["t"][0], tl["end"]), (86400, ep(2025, 11, 1, 4), ep(2025, 11, 6, 5)))
        self.assertEqual(tl["series"], [{"count": [1, 0, 0, 0, 1], "covered": [1, 0, 0, 0, 1], "outside": 0}])

    def test_weeks_start_on_monday_months_on_the_first(self):
        tl = self.s.timeline(sources=["yr"], tz=KYIV, bins=60)
        edges = [dt.datetime.fromtimestamp(x, dt.timezone.utc) for x in tl["t"] + [tl["end"]]]
        self.assertEqual((tl["step_s"], len(tl["t"]), tl["t"][0]), (604800, 53, ep(2025, 12, 28, 22)))    # пн 29 грудня 00:00 за Києвом
        self.assertEqual({(e.weekday(), e.hour) for e in edges}, {(6, 22), (6, 21)})                       # неділя ввечері UTC = понеділок 00:00
        self.assertEqual(sorted({b - a for a, b in zip(tl["t"], tl["t"][1:])}), [604800 - 3600, 604800, 604800 + 3600])
        self.assertEqual(tl["series"][0]["count"], direct(self.yr, tl))
        for bins in (20, 10):        # місяців 12: при bins=10 кроку більшого немає — лишається місяць
            tl = self.s.timeline(sources=["yr"], tz=KYIV, bins=bins)
            first = [ep(2025, 12, 31, 22)] + [ep(2026, m, d, 22 if m < 3 or m > 9 else 21)
                                              for m, d in zip(range(1, 12), (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30))]
            self.assertEqual((tl["step_s"], tl["t"], tl["end"]), (2592000, first, ep(2026, 12, 31, 22)))
            self.assertEqual(tl["series"][0]["count"], [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

    def test_date_column_sits_in_its_local_day(self):
        tl = self.s.timeline(sources=["days"], tz=KYIV, bins=30)
        self.assertEqual((tl["step_s"], tl["t"][0], len(tl["t"])), (86400, ep(2026, 4, 30, 21), 20))
        self.assertEqual((tl["series"][0]["column"], tl["series"][0]["count"]), ("day", [2] * 20))

    def test_date_column_never_gets_buckets_shorter_than_a_day(self):
        # 20 діб у 240 кошиків лягли б і по три години, але дата стоїть на півночі: решта доби була б «прогалиною»
        tl = self.s.timeline(sources=["days"])
        self.assertEqual((tl["step_s"], len(tl["t"]), tl["series"][0]["covered"]), (86400, 20, [1] * 20))
        mixed = self.s.timeline(sources=["days", "oct"], bins=2000)   # з набором-датою на шкалі — те саме й для решти рядів
        self.assertEqual((mixed["step_s"], [sum(s["covered"]) for s in mixed["series"]]), (86400, [20, 5]))
        self.assertEqual(self.s.timeline(sources=["oct"], bins=2000)["step_s"], 300)

    def test_reloaded_dataset_and_broken_filter_go_to_skipped(self):
        path = os.path.join(self.tmp.name, "re.parquet")
        rows = lambda n: write(path, t=ep(2026, 3, 1) + np.arange(n) * 60, lon=37.0 + np.arange(n) * 0.001, lat=np.full(n, 48.0))   # noqa: E731
        rows(120)
        self.root.tables.load(path, name="re")
        pts = self.s.call("show", {"targets": "re"})["views"][0]
        grid = self.s.call("show", {"targets": "re", "mode": "grid"})["views"][0]
        frame = lambda v: self.s.render_view(v["id"], ep(2026, 3, 1), ep(2026, 3, 1, 1))   # noqa: E731
        self.assertEqual(json.loads(frame(pts)[0])["n"], 60)
        rows(30)                                         # інший сеанс завантажив під тією самою назвою інші дані
        other = self.root.session("other")
        other.tables.load(path, name="re")
        for v in (pts, grid):                            # кадр не рахується з чужих даних: віддається збережене тіло
            self.assertEqual(frame(v), (self.s.views[v["id"]]["body"], "application/geo+json", {}))
        fresh = self.s.call("show", {"targets": "re"})["views"][0]
        self.assertEqual(json.loads(frame(fresh)[0])["n"], 30)
        # фільтр, який не вдається порахувати (стовпця вже немає), не лишає без шкали решту сцени
        broken = self.s._add_view({"dataset": "re", "mode": "tracks", "n": 1}, b"{}", "application/geo+json", {
            "name": "re", "where": [{"column": "nope", "op": "eq", "value": 1}], "zone": None, "time_from": None, "time_to": None, "tz": None})
        tl = self.s.timeline()
        self.assertEqual([(s["source"], s["views"], s["total"]) for s in tl["series"]], [("re", [fresh["id"]], 30)])
        self.assertEqual([x["view"] for x in tl["skipped"]], [pts["id"], grid["id"], broken["id"]])
        self.assertTrue(all("завантажено заново" in x["reason"] for x in tl["skipped"][:2]), tl["skipped"])
        self.assertIn("nope", tl["skipped"][2]["reason"])
        self.root.tables.drop("re")                      # набору вже немає — те саме: збережене тіло й причина в skipped
        self.assertEqual(frame(fresh), (self.s.views[fresh["id"]]["body"], "application/geo+json", {}))
        self.assertIn("не завантажено", self.s.timeline(views=[fresh["id"]])["skipped"][0]["reason"])

    def test_views_with_one_filter_share_a_series(self):
        b = [{"column": "typ", "op": "eq", "value": "b"}]
        v1, v2, v3, v4 = self.show(mode="points"), self.show(mode="grid", title="сітка"), self.show(where=b, title="тип b"), self.show(where=b)
        tl = self.s.timeline(views=[v1, v2, v3, v4, v1], sources=["ev"])
        self.assertEqual([(s["views"], s["total"]) for s in tl["series"]], [([v1, v2], 1296), ([v3, v4], 648)])   # source ev — той самий фільтр, що v1
        self.assertEqual([s["title"] for s in tl["series"]], [self.s.views[v1]["meta"]["title"], "тип b"])
        self.assertTrue(all(len(s["count"]) == len(s["covered"]) == len(tl["t"]) == 240 for s in tl["series"]))
        two = self.s.timeline(views=[v3], sources=["oct"], bins=40)        # різні набори — одна сітка над обома періодами
        self.assertEqual((two["step_s"], two["t"][0], two["end"]), (86400 * 7, ep(2026, 3, 23), ep(2026, 11, 2)))
        self.assertEqual([(s["source"], s["total"]) for s in two["series"]], [("ev", 648), ("oct", 120)])
        self.assertEqual(sum(two["series"][1]["covered"]), 2)             # жовтневий набір покриває лише свої два тижні

    def test_zone_filter(self):
        z = self.s.call("shape", {"kind": "polygon", "points": [[36.99, 47.9], [37.045, 47.9], [37.045, 48.2], [36.99, 48.2]]})["id"]
        v = self.show(within=z)
        tl = self.s.timeline(views=[v, self.show()])
        inside, whole = tl["series"]
        self.assertEqual(inside["count"], direct(self.ev[self.i % 10 < 5], tl))
        self.assertEqual((inside["total"], whole["total"], inside["covered"]), (648, 1296, whole["covered"]))

    def test_defaults_and_skipped(self):
        tl = self.s.timeline()                                              # відображень немає — усі набори з часом
        self.assertEqual([s["source"] for s in tl["series"]], ["ev", "oct", "yr", "days"])
        self.assertEqual([x["source"] for x in tl["skipped"]], ["plain"])
        self.assertIn("часового стовпця", tl["skipped"][0]["reason"])
        plain = self.s.call("show", {"targets": "plain"})["views"][0]["id"]
        old = self.s._add_view({"dataset": "ev", "mode": "points", "n": 0, "title": "старе"}, b"{}", "application/geo+json")["id"]
        tl = self.s.timeline()                                              # жодне відображення не має часу — знову набори
        self.assertEqual(len(tl["series"]), 4)
        self.assertEqual([x.get("view") for x in tl["skipped"]], [plain, old, None])
        v = self.show()
        tl = self.s.timeline()                                              # є відображення з часом — лише відображення
        self.assertEqual([(s["source"], s["views"]) for s in tl["series"]], [("ev", [v])])
        self.assertEqual([x["view"] for x in tl["skipped"]], [plain, old])
        only = self.s.timeline(sources=["plain"], tz=KYIV)
        self.assertEqual(only, {"tz": KYIV, "step_s": None, "t": [], "end": None, "series": [], "skipped": only["skipped"]})
        self.assertEqual(GeoService().timeline(), {"tz": "UTC", "step_s": None, "t": [], "end": None, "series": [], "skipped": []})

    def test_errors_and_no_step_log(self):
        with self.assertRaises(NotFound):
            self.s.timeline(views=["v99"])
        with self.assertRaises(NotFound):
            self.s.timeline(sources=["nope"])
        with self.assertRaisesRegex(ValueError, "часовий пояс"):
            self.s.timeline(sources=["ev"], tz="Nowhere/City")
        with self.assertRaisesRegex(ValueError, "bins"):
            self.s.timeline(sources=["ev"], bins="багато")
        self.assertEqual(self.s.steps_after(0), [])


class Http(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = os.path.join(self.tmp.name, "ev.parquet")
        write(path, t=ep(2026, 3, 27) + np.arange(96) * 3600, lon=np.full(96, 37.0), lat=np.full(96, 48.0))   # щогодини, 27–30 березня
        GA._SVC = None
        GA.service().tables.load(path, name="ev")
        app = FastAPI()
        app.include_router(GA.router)
        self.c = TestClient(app)

    def tearDown(self):
        GA._SVC = None
        self.tmp.cleanup()

    def test_route(self):
        get = lambda q="": self.c.get("/api/geo/timeline" + q)
        v = self.c.post("/api/geo/call/show?session=a", json={"targets": "ev"}).json()["views"][0]["id"]
        steps = len(self.c.get("/api/geo/steps?session=a").json()["steps"])
        tl = get(f"?session=a&view={v}&view={v}&source=ev&tz={KYIV}&bins=10").json()
        days = [ep(2026, 3, 26, 22), ep(2026, 3, 27, 22), ep(2026, 3, 28, 22), ep(2026, 3, 29, 21), ep(2026, 3, 30, 21)]
        self.assertEqual((tl["tz"], tl["step_s"], tl["t"], tl["end"]), (KYIV, 86400, days, ep(2026, 3, 31, 21)))
        self.assertEqual([(s["views"], s["count"], s["covered"], s["total"]) for s in tl["series"]], [([v], [22, 24, 23, 24, 3], [1] * 5, 96)])
        self.assertEqual(get("?session=a").json()["series"][0]["views"], [v])           # без параметрів — відображення сеансу
        self.assertEqual(get().json()["series"][0]["views"], [])                         # спільна сцена без відображень — набори
        self.assertEqual(len(self.c.get("/api/geo/steps?session=a").json()["steps"]), steps)
        self.assertEqual([get(q).status_code for q in (f"?view={v}", "?source=nope", "?tz=Nowhere/City", "?bins=abc", "?session=a b")],
                         [404, 404, 400, 400, 400])


if __name__ == "__main__":
    unittest.main()
