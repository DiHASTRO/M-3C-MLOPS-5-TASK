import unittest

import pandas as pd

from config import DRIFT_THRESHOLD
from drift import drift_score
from prepare import split_data
from report import analyze
from routing import choose_group


class PipelineTest(unittest.TestCase):
    def test_split_and_drift(self):
        old, current, test = split_data()
        self.assertEqual(len(set(old.index) | set(current.index) | set(test.index)), 357)
        self.assertGreater(drift_score(old, current), DRIFT_THRESHOLD)
        self.assertLessEqual(drift_score(old, split_data(stable=True)[1]), DRIFT_THRESHOLD)
        self.assertEqual(drift_score(current, current), 0)

    def test_traffic(self):
        for percent in (0, 30, 50, 100):
            groups = [choose_group(i, percent) for i in range(100)]
            self.assertEqual(groups.count("B"), percent)

    def test_promotion(self):
        rows = pd.DataFrame({
            "user_id": range(100), "group": ["A"] * 50 + ["B"] * 50,
            "version": ["1"] * 50 + ["2"] * 50, "target": [0, 1] * 50,
            "prediction": [0] * 50 + [0, 1] * 25,
        })
        rows["probability"] = rows.prediction * 0.8 + 0.1
        self.assertTrue(analyze(rows)["winner"])
        self.assertFalse(analyze(rows.iloc[:60])["winner"])
        rows["prediction"] = rows.target
        self.assertFalse(analyze(rows)["winner"])
        with self.assertRaises(ValueError):
            analyze(pd.concat([rows, rows]))


if __name__ == "__main__":
    unittest.main()
