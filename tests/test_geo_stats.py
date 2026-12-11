"""Статистичне ядро порівнянь і відхилень на синтетичних даних із відомою відповіддю."""
import json
import unittest

import numpy as np

from geo import stats as S


def _group(name, counts, exposure=None, unit="km"):
    return {"name": name, "counts": counts, "exposure": exposure, "exposure_unit": unit if exposure else None,
            "coverage": None}


class CompareTest(unittest.TestCase):
    def test_equal_rates_give_high_p(self):
        r = S.compare([_group("a", {"_all": 100}, 10.0), _group("b", {"_all": 102}, 10.0)])
        row, = r["rows"]
        self.assertGreater(row["p"], 0.5)
        self.assertAlmostEqual(row["rate_ratio"], 1.02)
        self.assertEqual(r["reference"], "a")
        json.dumps(r)

    def test_rate_normalised_by_exposure(self):
        # удвічі більше подій на вдвічі довшій трасі — та сама інтенсивність
        same = S.compare([_group("коротка", {"_all": 60}, 10.0), _group("довга", {"_all": 120}, 20.0)])
        self.assertGreater(same["rows"][0]["p"], 0.5)
        self.assertAlmostEqual(same["rows"][0]["rate_ratio"], 1.0)
        triple = S.compare([_group("коротка", {"_all": 60}, 10.0), _group("довга", {"_all": 360}, 20.0)])
        self.assertLess(triple["rows"][0]["q"], 1e-6)
        self.assertAlmostEqual(triple["rows"][0]["rate_ratio"], 3.0)

    def test_missing_exposure_falls_back_to_shares(self):
        r = S.compare([_group("до", {"ліс": 50, "поле": 50}), _group("після", {"ліс": 90, "поле": 10}, 5.0)],
                      reference="до")
        self.assertTrue(any("частки" in n for n in r["notes"]))
        forest = next(x for x in r["rows"] if x["key"] == "ліс")
        self.assertIsNone(forest["rate_ratio"])
        self.assertAlmostEqual(forest["share_ratio"], 1.8)
        self.assertLess(forest["q"], 0.001)
        json.dumps(r)

    def test_events_vs_background_ranks_overrepresented_class_first(self):
        bg = _group("тло", {"ліс": 300, "поле": 600, "схил": 100})
        ev = _group("події", {"ліс": 60, "поле": 30, "схил": 10})
        r = S.compare([bg, ev])
        self.assertEqual(r["rows"][0]["key"], "ліс")
        self.assertAlmostEqual(r["rows"][0]["share_ratio"], 2.0)

    def test_small_counts_noted(self):
        r = S.compare([_group("a", {"x": 1, "y": 40}, 1.0), _group("b", {"x": 2, "y": 50}, 1.0)])
        self.assertTrue(any("менше" in n for n in r["notes"]))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            S.compare([_group("a", {"x": 1}, 0.0), _group("b", {"x": 1}, 1.0)])
        with self.assertRaises(ValueError):
            S.compare([_group("a", {"x": 1}), _group("b", {"x": 1})], reference="c")


class IdDiffTest(unittest.TestCase):
    def test_counts(self):
        r = S.id_diff([1, 2, 3, 4], np.array([3, 4, 5]))
        self.assertEqual((r["new"], r["not_seen"], r["persisted"]), (1, 2, 2))
        self.assertEqual(r["not_seen_sample"], [1, 2])
        json.dumps(r)
        self.assertEqual(len(S.id_diff(range(100), [])["not_seen_sample"]), 20)


def _rhythm_table(rng, rows=40, cols=30):
    week = np.tile([1.0, 1.0, 1.0, 1.0, 1.2, 3.0, 3.0], cols // 7 + 1)[:cols]
    row = np.full(rows, 10.0)
    row[7] = 60.0                                   # завжди жвава ділянка
    return rng.poisson(np.outer(row, week))


class OutliersTest(unittest.TestCase):
    def test_expected_margins(self):
        e = S.expected(np.array([[1, 3], [2, 4]]))
        np.testing.assert_allclose(e.sum(axis=0), [3, 7])
        np.testing.assert_allclose(e.sum(axis=1), [4, 6])

    def test_rhythm_and_busy_row_not_flagged(self):
        t = _rhythm_table(np.random.default_rng(1))
        r = S.outliers(list(range(40)), list(range(30)), t)
        self.assertLessEqual(r["flagged"], 1)
        self.assertEqual(r["tested"] + r["skipped_small"], 1200)

    def test_spike_flagged(self):
        t = _rhythm_table(np.random.default_rng(2))
        t[12, 3] += 40
        r = S.outliers([f"д{i}" for i in range(40)], [f"day{j}" for j in range(30)], t)
        top = r["cells"][0]
        self.assertEqual((top["row"], top["col"]), ("д12", "day3"))
        self.assertGreater(top["ratio"], 3)
        json.dumps(r)

    def test_small_cells_skipped(self):
        t = np.ones((5, 4), dtype=int)
        r = S.outliers(range(5), range(4), t)
        self.assertEqual((r["tested"], r["skipped_small"], r["flagged"]), (0, 20, 0))
        self.assertTrue(r["notes"])

    def test_noise_controlled(self):
        t = np.random.default_rng(3).poisson(8.0, (40, 30))
        r = S.outliers(range(40), range(30), t)
        self.assertGreater(r["tested"], 1000)
        self.assertLessEqual(r["flagged"], 1)


class TrendTest(unittest.TestCase):
    def test_monotone_and_noise(self):
        rng = np.random.default_rng(4)
        days = np.arange(30)
        up = S.trend(days, 10 + 0.5 * days + rng.normal(0, 1, 30))
        self.assertEqual(up["direction"], "зростає")
        self.assertAlmostEqual(up["slope"], 0.5, delta=0.1)
        flat = S.trend(days, rng.normal(10, 1, 30))
        self.assertEqual(flat["direction"], "без тренду")
        self.assertTrue(S.trend([0, 1, 2], [3, 2, 1])["notes"])

    def test_trends_with_gaps(self):
        rng = np.random.default_rng(5)
        days = np.arange(30)
        v = np.vstack([rng.normal(10, 1, 30) for _ in range(10)])
        v[4] = 20 - 0.4 * days + rng.normal(0, 1, 30)
        v[4, 10:15] = np.nan                         # дні без даних не нулі
        res = S.trends([f"k{i}" for i in range(10)], days, v)
        self.assertEqual([r["key"] for r in res if r["direction"] != "без тренду"], ["k4"])
        self.assertEqual(res[4]["direction"], "спадає")
        self.assertEqual(res[4]["n"], 25)
        json.dumps(res)


if __name__ == "__main__":
    unittest.main()
