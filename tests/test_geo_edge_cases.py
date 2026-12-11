"""Крайні випадки аналітики: доби з даними, порожні значення, межі часу в поясі, повтор вершини, координати як «ідентифікатор»."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import duckdb
import numpy as np
from shapely.geometry import LineString

from geo import keys
from geo.service import GeoService
from geo.tables import Tables


class EdgeCases(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="geo-edge-")
        self.env = mock.patch.dict(os.environ, {"GEO_LOAD_DIR": self.tmp})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def file(self, name, sql):
        path = os.path.join(self.tmp, name)
        duckdb.connect().execute(f"copy ({sql}) to '{path}' (format parquet)")
        return path

    def test_days_with_data_count_the_whole_set(self):
        # тип B рідкісний і скупчений у другому періоді — інтенсивність на добу однакова, бо спостерігались усі 20 діб
        self.file("ev.parquet", """
            select 37.0 lon, 48.0 lat, timestamp '2026-01-01 12:00' + to_days(d) t, 'A' typ from range(20) r(d)
            union all select 37.0, 48.0, timestamp '2026-01-01 13:00' + to_days(d), 'B' from range(10) r(d)
            union all select 37.0, 48.0, timestamp '2026-01-11 13:00' + to_days(d % 2), 'B' from range(10) r(d)""")
        s = GeoService()
        s.call("load", {"path": "ev.parquet", "name": "ev"})
        r = s.call("compare", {"source": "ev", "where": [{"column": "typ", "op": "eq", "value": "B"}],
                               "groups": [{"name": "p1", "time_to": "2026-01-10"}, {"name": "p2", "time_from": "2026-01-11"}]})
        self.assertEqual([g["coverage"]["days_with_data"] for g in r["groups"]], [10, 10])
        self.assertAlmostEqual(r["rows"][0]["rate_ratio"], 1.0)

    def test_values_drop_empty_ids_and_times(self):
        t = Tables()
        t.load(self.file("n.parquet", """select * from (values (37.0, 48.0, 1, timestamp '2026-01-01 00:00'),
            (37.0, 48.0, null, timestamp '2026-01-01 01:00'), (37.0, 48.0, 2, null), (37.0, 48.0, 1, timestamp '2026-01-01 02:00'))
            v(lon, lat, obj, t)"""))
        v = t.values("n", ["obj", "t"])
        self.assertEqual((v["obj"].tolist(), v["dropped"]), ([1, 1], 2))          # ні вигаданого об'єкта 0, ні 1970 року

    def test_time_bounds_in_zone_tz(self):
        t = Tables()
        t.load(self.file("k.parquet", """select 37.0 lon, 48.0 lat, * from (values (timestamp '2024-02-29 22:30'),
            (timestamp '2024-03-15 12:00'), (timestamp '2024-03-31 22:30')) v(t)"""))
        r = t.aggregate("k", ["time:day"], tz="Europe/Kyiv", time_from="2024-03-01", time_to="2024-03-31")
        self.assertEqual([x[0][:10] for x in r["rows"]], ["2024-03-01", "2024-03-15"])   # місцеві 00:30 1 березня — так, 1 квітня — ні
        self.assertEqual(t.count("k", time_from="2024-03-31T23:00:00+00:00"), 0)         # зсув у рядку враховано

    def test_repeated_end_vertex_still_cuts_ends(self):
        line = LineString([(30.0, 50.0), (30.0, 50.0), (30.02, 50.0)])
        v, _ = keys.along(line, np.array([29.999, 29.9995]), np.array([50.0, 50.0]), 500, 200)
        self.assertTrue(np.isnan(v).all())

    def test_coordinates_are_not_object_ids(self):
        t = Tables()
        card = t.load(self.file("st.parquet", """select 37.0 + (i % 20) * 0.01 lon, 48.0 lat, 's' || (i % 20) station,
            timestamp '2026-01-01' + to_hours(i // 20) t from range(400) r(i)"""))
        self.assertEqual([c["column"] for c in card["object_id_candidates"]], ["station"])

    def test_wall_time_of_a_clock_change(self):
        t = Tables()
        t.load(self.file("w.parquet", "select 37.0 lon, 48.0 lat, timestamp '2026-10-25 00:30' t"))
        utc = lambda s: duckdb.connect().execute("select epoch(cast(? as timestamp))", [s]).fetchone()[0]
        kyiv = lambda s: t.wall_s("w", s, "Europe/Kyiv")
        self.assertEqual(kyiv("2026-10-25T03:00:00"), utc("2026-10-25 00:00"))   # повторювана година — від першої появи
        self.assertEqual(kyiv("2026-10-25T04:00:00"), utc("2026-10-25 02:00"))   # тож кошик «03:00» триває дві години
        self.assertEqual(kyiv("2026-10-25T02:00:00"), utc("2026-10-24 23:00"))
        self.assertEqual(kyiv("2026-03-29T04:00:00"), utc("2026-03-29 01:00"))   # година після пропущеної
        self.assertEqual(kyiv("2026-03-29T02:00:00"), utc("2026-03-29 00:00"))
        # пропущена година (03:00–04:00 за Києвом) миті не має: береться та, куди стрибнув годинник, — кошик «03:00» порожній
        self.assertEqual(kyiv("2026-03-29T03:00:00"), utc("2026-03-29 01:00"))
        # пояс, де пропускається північ: на Кубі 8 березня 2026 після 23:59 одразу 01:00, тож доба починається о 05:00 UTC
        havana = lambda s: t.wall_s("w", s, "America/Havana")
        self.assertEqual([havana(f"2026-03-0{d}T00:00:00") for d in (7, 8, 9)],
                         [utc("2026-03-07 05:00"), utc("2026-03-08 05:00"), utc("2026-03-09 04:00")])
        self.assertEqual(t.wall_s("w", "2026-10-25T03:00:00"), utc("2026-10-25 03:00"))

    def test_timeline_cuts_stray_dates_and_skips_scattered_sets(self):
        # some: 480 годин січня 2026 і три «порожні» дати (1970, 1970, 9999) — шкала лишається січнем, а ці рядки названо в outside
        self.file("some.parquet", """select 37.0 lon, 48.0 lat, ['a', 'b'][i % 2 + 1] kind, timestamp '2026-01-01' + to_hours(i) t from range(480) r(i)
            union all select 37.0, 48.0, 'a', * from (values (timestamp '1970-01-01'), (timestamp '1970-01-01'), (timestamp '9999-12-31')) v(t)""")
        # far: дат усього дві, між ними дві тисячі років — тут розкидана сама маса рядків, шкалу з неї не скласти
        self.file("far.parquet", "select 37.0 lon, 48.0 lat, * from (values (timestamp '0001-01-01'), (timestamp '2026-01-01')) v(t)")
        self.file("ok.parquet", "select 37.0 lon, 48.0 lat, timestamp '2026-01-01' + to_hours(i) t from range(48) r(i)")
        s = GeoService()
        for name in ("some", "far", "ok"):
            s.call("load", {"path": f"{name}.parquet", "name": name})
        utc = lambda x: duckdb.connect().execute("select epoch(cast(? as timestamp))", [x]).fetchone()[0]
        self.assertEqual(s.tables.time_fence("some"), [utc("2026-01-01 00:00"), utc("2026-01-20 23:00")])
        r = s.timeline()
        self.assertEqual(([x["source"] for x in r["series"]], [x["source"] for x in r["skipped"]]), (["some", "ok"], ["far"]))
        self.assertIn("розкидані", r["skipped"][0]["reason"])
        self.assertEqual((r["step_s"], r["t"][0], r["end"]), (10800, utc("2026-01-01 00:00"), utc("2026-01-21 00:00")))
        self.assertEqual([(x["total"], x["outside"], x["filtered"]) for x in r["series"]], [(480, 3, False), (48, 0, False)])
        # outside — рядки фільтра ряду, а не всього набору: серед рядків «b» далеких дат немає
        v = s.call("show", {"targets": "some", "where": [{"column": "kind", "op": "eq", "value": "b"}],
                            "time_from": "2026-01-02", "time_to": "2026-01-03"})["views"][0]
        b = s.timeline(views=[v["id"]])["series"][0]
        self.assertEqual((b["total"], b["outside"], b["filtered"], b["window"]), (240, 0, True, [utc("2026-01-02 00:00"), utc("2026-01-04 00:00")]))
        self.assertEqual([type(x) for x in b["window"]], [int, int])
        # кадр відображення далекі дати не губить: вони просто поза шкалою
        self.assertEqual(s.tables.count("some"), 483)


if __name__ == "__main__":
    unittest.main()
