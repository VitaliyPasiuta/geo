import datetime as dt
import os
import tempfile
import time
import unittest

import duckdb
import numpy as np

from geo.tables import Tables


class TimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        con = duckdb.connect()
        con.execute("set TimeZone='UTC'")
        # 2024-01-01 is a Monday; the 23:30 UTC event is already Tuesday in Kyiv (UTC+2)
        cls.tz_path = os.path.join(cls.tmp.name, "events_tz.parquet")
        con.execute(f"""copy (select * from (values
            (1, 33.1, 47.1, timestamptz '2024-01-01 10:00:00+00'),
            (2, 33.2, 47.2, timestamptz '2024-01-01 23:30:00+00'),
            (3, 33.3, 47.3, timestamptz '2024-01-02 03:00:00+03')) v(uid, lon, lat, t))
            to '{cls.tz_path}' (format parquet)""")

        # track-like set: 8 objects moving in small steps, plus a unique id and a 3-value random category
        rng = np.random.default_rng(3)
        obj, step = np.repeat(np.arange(8), 40), np.tile(np.arange(40), 8)
        n = len(obj)
        con.register("src", {"obj": obj, "step": step, "i": np.arange(n), "kind": rng.integers(0, 3, n),
                             "lon": rng.uniform(33, 34, 8)[obj] + step * 1e-4, "lat": rng.uniform(47, 48, 8)[obj] + step * 1e-4})
        cls.track_path = os.path.join(cls.tmp.name, "tracks.parquet")
        con.execute(f"""copy (select 'o' || obj as object, i as uid, ['a','b','c'][kind + 1] as kind, lon, lat,
                              timestamp '2024-03-01' + to_minutes(cast(step * 10 + obj as bigint)) as t
                              from src order by t) to '{cls.track_path}' (format parquet)""")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_tz_aware_load_is_utc(self):
        tb = Tables()
        card = tb.load(self.tz_path, name="ev")
        self.assertEqual(card["time_column"], "t")
        self.assertEqual(next(c for c in card["columns"] if c["name"] == "t")["type"], "TIMESTAMP")
        self.assertEqual(card["time_range"], ["2024-01-01T10:00:00", "2024-01-02T00:00:00"])
        self.assertEqual(tb.count("ev", time_from="2024-01-01T23:00:00"), 2)
        self.assertEqual(tb.count("ev", time_to="2024-01-01"), 2)
        self.assertEqual(len(tb.points("ev")["lon"]), 3)

    def test_day_buckets_do_not_depend_on_process_tz(self):
        old = os.environ.get("TZ")
        results = []
        try:
            for zone in ("America/New_York", "Asia/Tokyo"):
                os.environ["TZ"] = zone
                time.tzset()
                tb = Tables()
                tb.load(self.tz_path, name="ev")
                results.append(tb.aggregate("ev", ["time:day"])["rows"])
        finally:
            if old is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old
            time.tzset()
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], [["2024-01-01T00:00:00", 2], ["2024-01-02T00:00:00", 1]])

    def test_tz_shifts_buckets(self):
        tb = Tables()
        tb.load(self.tz_path, name="ev")
        kyiv = tb.aggregate("ev", ["time:day"], tz="Europe/Kyiv")["rows"]
        self.assertEqual(kyiv, [["2024-01-01T00:00:00", 1], ["2024-01-02T00:00:00", 2]])
        self.assertEqual(tb.aggregate("ev", ["time:dow"])["rows"], [[1, 2], [2, 1]])
        self.assertEqual(tb.aggregate("ev", ["time:dow"], tz="Europe/Kyiv")["rows"], [[1, 1], [2, 2]])
        self.assertEqual(tb.aggregate("ev", ["time:hourofday"])["rows"], [[0, 1], [10, 1], [23, 1]])
        self.assertEqual(tb.aggregate("ev", ["time:hourofday"], tz="Europe/Kyiv")["rows"], [[1, 1], [2, 1], [12, 1]])
        with self.assertRaisesRegex(ValueError, "часовий пояс"):
            tb.aggregate("ev", ["time:day"], tz="Nowhere/City")
        with self.assertRaisesRegex(ValueError, "time:hourofday"):
            tb.aggregate("ev", ["time:minute"])

    def test_object_id_candidates(self):
        tb = Tables()
        card = tb.load(self.track_path, name="tr")
        found = {c["column"]: c for c in card["object_id_candidates"]}
        self.assertEqual(list(found), ["object"])
        self.assertEqual(found["object"]["distinct"], 8)
        self.assertEqual(found["object"]["rows_per_value"], 40)
        self.assertTrue(found["object"]["reason"])
        self.assertEqual(tb.load(self.tz_path, name="ev")["object_id_candidates"], [])


if __name__ == "__main__":
    unittest.main()
