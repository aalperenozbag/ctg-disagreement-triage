"""Regression and numerical checks for the Stage 2 reliability analysis."""

import sys
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reliability_analysis import (agreement_coefficients, group_bootstrap, build_lowess_curve,
                                  blockwise_reference_alpha, REFERENCE_BLOCK_SIZE)


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([[10, 20, 30], [15, 25, 35], [25, 35, 45],
                                [35, 45, 55], [40, 50, 60]], dtype=float)

    def test_perfect_agreement(self):
        scores = np.repeat(np.arange(10., 60., 10.)[:, None], 3, axis=1)
        np.testing.assert_allclose(agreement_coefficients(scores), [1, 1, 1])

    def test_known_constant_bias_icc(self):
        # Between-unit sample variance=162.5, rater variance=100, residual=0.
        variance = self.scores[:, 0].var(ddof=1)
        expected = [variance / (variance + 100), variance / (variance + 100/3)]
        np.testing.assert_allclose(agreement_coefficients(self.scores)[:2], expected)

    def test_interval_alpha_pairwise_definition(self):
        observed = np.mean([(a-b)**2 for row in self.scores for a,b in combinations(row, 2)])
        expected = np.mean([(a-b)**2 for a,b in combinations(self.scores.ravel(), 2)])
        self.assertAlmostEqual(agreement_coefficients(self.scores)[2], 1-observed/expected)

    def test_negative_alpha_retained(self):
        scores = np.tile([20., 50., 80.], (4, 1))
        self.assertLess(agreement_coefficients(scores)[2], 0)

    def test_invariance_to_rater_order_and_common_shift(self):
        expected = agreement_coefficients(self.scores)
        np.testing.assert_allclose(agreement_coefficients(self.scores[:, ::-1] + 10), expected)

    def test_reject_invalid_ratings(self):
        for scores in [np.ones((4, 3)), np.ones((1, 3)), np.ones((4, 2)),
                       np.array([[1, 2, 3], [1, 2, np.nan]])]:
            with self.subTest(shape=scores.shape), self.assertRaises(ValueError):
                agreement_coefficients(scores)

    def test_bootstrap_matches_manual_group_resampling(self):
        groups = np.array([1, 1, 2, 3, 3])
        blocks = [np.array([0, 1]), np.array([2]), np.array([3, 4])]
        rng = np.random.default_rng(42)
        expected = []
        for _ in range(20):
            draw = rng.integers(0, 3, size=3)
            expected.append(agreement_coefficients(self.scores[np.concatenate([blocks[j] for j in draw])]))
        actual = group_bootstrap(self.scores, groups, n_boot=20, seed=42)
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_array_equal(actual, group_bootstrap(self.scores, groups, n_boot=20, seed=42))

    def test_reject_invalid_groups(self):
        for groups in [[1, 2], [1, 1, 1, 1, 1], [1, 2, 3, 4, np.nan]]:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                group_bootstrap(self.scores, groups, n_boot=10)

    @staticmethod
    def pairwise_reference(reliability_data, level_of_measurement):
        if level_of_measurement != "interval":
            raise ValueError("Expected interval alpha.")
        scores = reliability_data.T
        observed = np.mean([(a-b)**2 for row in scores for a,b in combinations(row, 2)])
        expected = np.mean([(a-b)**2 for a,b in combinations(scores.ravel(), 2)])
        return 1-observed/expected

    def test_blockwise_alpha_matches_full_pairwise(self):
        rng = np.random.default_rng(42)
        scores = rng.normal(70, 8, size=(2*REFERENCE_BLOCK_SIZE+1, 3))
        calls = []

        def reference(reliability_data, level_of_measurement):
            calls.append(reliability_data.shape[1])
            return self.pairwise_reference(reliability_data, level_of_measurement)

        actual = blockwise_reference_alpha(scores, reference)
        expected = self.pairwise_reference(scores.T, "interval")
        self.assertAlmostEqual(actual, expected, places=12)
        self.assertEqual(calls, [REFERENCE_BLOCK_SIZE, REFERENCE_BLOCK_SIZE, 1])

    def test_blockwise_alpha_handles_constant_blocks(self):
        scores = np.vstack([np.full((REFERENCE_BLOCK_SIZE, 3), 40.), self.scores])
        self.assertAlmostEqual(blockwise_reference_alpha(scores, self.pairwise_reference),
                               self.pairwise_reference(scores.T, "interval"), places=12)
        with self.assertRaises(ValueError):
            blockwise_reference_alpha(np.full((4, 3), 40.), self.pairwise_reference)

    def test_lowess_linear_data(self):
        x = np.linspace(40, 90, 80)
        curve = build_lowess_curve(pd.DataFrame({"doctoravg": x, "D_SD": 0.1*x + 1}))
        self.assertEqual(len(curve), 200)
        self.assertTrue(curve["doctoravg"].is_monotonic_increasing)
        np.testing.assert_allclose(curve["lowess_D_SD"], 0.1*curve["doctoravg"]+1, atol=1e-8)
        self.assertEqual(curve["doctoravg"].iloc[0], x.min())
        self.assertEqual(curve["doctoravg"].iloc[-1], x.max())

    def test_lowess_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_lowess_curve(pd.DataFrame({"doctoravg": [1, 2, 3], "D_SD": [1, 2, np.nan]}))
        with self.assertRaises(ValueError):
            build_lowess_curve(pd.DataFrame({"doctoravg": [1, 1, 1], "D_SD": [1, 2, 3]}))


if __name__ == "__main__":
    unittest.main()
