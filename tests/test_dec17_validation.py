"""Regression checks for the 17 December validation."""
import unittest

import pandas as pd

from src.dec17_validation import DEST, calibration_stats, validate_delivery


class ValidationTests(unittest.TestCase):
    def test_bin_boundaries_and_unequal_folds(self):
        p = pd.DataFrame(dict(repeat=[1]*4, outer_fold=[1, 1, 1, 2],
                              probability=[0, .1, .5, 1], D_high=[0, 0, 1, 0]))
        fold, curve, pooled = calibration_stats(p)
        self.assertEqual(curve.n.to_dict(), {0: 2, 4: 1, 9: 1})
        self.assertAlmostEqual(fold.mean(), (.26 / 3 + 1) / 2)
        self.assertAlmostEqual(pooled, 1.26 / 4)

    def test_invalid_inputs(self):
        for event, probability in [(2, .5), (1, 1.01), (0, float("nan"))]:
            with self.assertRaises(ValueError):
                calibration_stats(pd.DataFrame({"D_high": [event], "probability": [probability]}))

    def test_summary_from_tracked_inputs(self):
        summary = validate_delivery()
        self.assertEqual(summary.folds.tolist(), [15]*4)
        pd.testing.assert_frame_equal(summary, pd.read_csv(DEST / "summary.csv"))
