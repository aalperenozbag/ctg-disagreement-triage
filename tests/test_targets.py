"""Unit tests for fixed and fold-dependent CTG targets."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from targets import (  # noqa: E402
    build_targets, build_fold_targets, calculate_d_b,
    fit_high_threshold, apply_high_threshold,
)


def example_data(rows, first_id=1, first_group=10):
    df = pd.DataFrame(rows, columns=["doctor1", "doctor2", "doctor3"])
    df["sequence_id"] = np.arange(first_id, first_id + len(df))
    df["source_record_group"] = np.arange(first_group, first_group + len(df))
    df["doctoravg"] = df[["doctor1", "doctor2", "doctor3"]].mean(axis=1)
    return df


class TargetTests(unittest.TestCase):
    def test_equal_scores(self):
        out = build_targets(example_data([[50, 50, 50]])).iloc[0]
        for name in ["D_SD", "D_range", "D_B_doctor1", "D_B_doctor2", "D_B_doctor3"]:
            self.assertEqual(out[name], 0)
        self.assertEqual(out["doctoravg"], 50)

    def test_known_scores(self):
        out = build_targets(example_data([[40, 50, 60]])).iloc[0]
        for name, expected in {"D_SD": 10, "D_range": 20, "doctoravg": 50,
                               "D_B_doctor1": 15, "D_B_doctor2": 10,
                               "D_B_doctor3": 15}.items():
            self.assertAlmostEqual(out[name], expected)

    def test_first_real_row_from_eda(self):
        out = build_targets(example_data([[78.1, 66.7, 88.4]])).iloc[0]
        self.assertAlmostEqual(out["D_SD"], 10.85464570280087)
        self.assertAlmostEqual(out["D_range"], 21.7)
        self.assertAlmostEqual(out["D_B_doctor1"], 10.85)
        self.assertAlmostEqual(out["D_B_doctor2"], 16.55)
        self.assertAlmostEqual(out["D_B_doctor3"], 16.0)

    def test_reject_missing_or_invalid_scores(self):
        for scores in [[40, np.nan, 60], [40, np.inf, 60], [40, 101, 60]]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                build_targets(example_data([scores]))

    def test_reject_duplicate_id_or_wrong_mean(self):
        df = example_data([[40, 50, 60], [20, 30, 40]])
        df.loc[1, "sequence_id"] = df.loc[0, "sequence_id"]
        with self.assertRaises(ValueError):
            build_targets(df)
        df = example_data([[40, 50, 60]])
        df.loc[0, "doctoravg"] = 51
        with self.assertRaises(ValueError):
            build_targets(df)

    def test_no_global_fold_targets(self):
        out = build_targets(example_data([[40, 50, 60]]))
        self.assertNotIn("D_high", out.columns)
        self.assertNotIn("D_adj", out.columns)

    def test_train_only_fit_unchanged_by_evaluation_scores(self):
        train = example_data([[40, 50, 60], [30, 50, 70], [45, 50, 55]])
        test_a = example_data([[0, 50, 100]], 100, 200)
        test_b = example_data([[50, 50, 50]], 100, 200)
        tr_a, ev_a, threshold_a, bias_a = build_fold_targets(train, test_a)
        tr_b, ev_b, threshold_b, bias_b = build_fold_targets(train, test_b)
        self.assertEqual(threshold_a, threshold_b)
        self.assertAlmostEqual(threshold_a, 16)
        pd.testing.assert_series_equal(bias_a, bias_b)
        np.testing.assert_allclose(bias_a, [-35/3, 0, 35/3])
        pd.testing.assert_frame_equal(tr_a, tr_b)
        self.assertEqual(ev_a["D_high"].iloc[0], 1)
        self.assertEqual(ev_b["D_high"].iloc[0], 0)
        self.assertNotEqual(ev_a["D_adj"].iloc[0], ev_b["D_adj"].iloc[0])

    def test_constant_rater_bias_removed(self):
        train = example_data([[40, 50, 60], [50, 60, 70]])
        test = example_data([[60, 70, 80]], 100, 200)
        _, eval_targets, _, _ = build_fold_targets(train, test)
        self.assertAlmostEqual(eval_targets["D_adj"].iloc[0], 0)

    def test_group_overlap_rejected(self):
        train = example_data([[40, 50, 60]])
        test = example_data([[30, 40, 50]], 100, 10)
        with self.assertRaisesRegex(ValueError, "source group overlap"):
            build_fold_targets(train, test)

    def test_threshold_ties(self):
        train = example_data([[40, 50, 60], [50, 60, 70]])
        threshold = fit_high_threshold(train)
        self.assertEqual(apply_high_threshold(train, threshold).tolist(), [1, 1])

    def test_unknown_reader(self):
        with self.assertRaises(ValueError):
            calculate_d_b(example_data([[40, 50, 60]]), "doctor4")


if __name__ == "__main__":
    unittest.main()
