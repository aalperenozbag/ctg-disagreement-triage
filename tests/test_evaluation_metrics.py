"""Unit tests for shared fold metrics and paired source-group bootstrap."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluation_metrics import (
    calculate_mae, calculate_rmse, calculate_spearman, calculate_pr_auc,
    score_predictions,
)
from src.group_bootstrap import align_predictions, paired_group_bootstrap, _weighted_ap


def predictions():
    """Unequal group sizes and two repeats, with different group fold assignments."""
    rows = []
    for repeat in (1, 2):
        sequence = 0
        for group in range(8):
            for j in range(2 + group % 3):
                sequence += 1
                truth = float(j + group % 3)
                rows.append(dict(sequence_id=sequence, source_record_group=group,
                                 scenario="A", reader=np.nan, target="D_SD",
                                 repeat=repeat, outer_fold=1 + ((group // 2 + repeat) % 2),
                                 seed=41 + repeat, model="K2", y_true=truth,
                                 D_high=int(j > 0), y_pred=truth + 1 + group / 4,
                                 y_score=float((j + group) % 3)))
    base = pd.DataFrame(rows)
    candidate = base.assign(model="M1", y_pred=base.y_true + 0.25,
                            y_score=base.D_high.astype(float))
    return base, candidate


class MetricTests(unittest.TestCase):
    def test_known_errors(self):
        self.assertAlmostEqual(calculate_mae([1, 2, 3], [1, 4, 2]), 1.0)
        self.assertAlmostEqual(calculate_rmse([1, 2, 3], [1, 4, 2]), np.sqrt(5 / 3))
        self.assertEqual(calculate_mae([1, 2], [1, 2]), 0)

    def test_spearman_order_and_ties(self):
        self.assertAlmostEqual(calculate_spearman([1, 2, 3], [2, 4, 9]), 1)
        self.assertAlmostEqual(calculate_spearman([1, 2, 3], [9, 4, 2]), -1)
        self.assertAlmostEqual(calculate_spearman([1, 2, 3], [1, 1, 3]), np.sqrt(3) / 2)

    def test_constant_truth_or_prediction(self):
        self.assertTrue(np.isnan(calculate_spearman([1, 1], [1, 2])))
        self.assertTrue(np.isnan(calculate_spearman([1, 2], [3, 3])))
        self.assertTrue(np.isnan(calculate_spearman([1], [2])))

    def test_ap_perfect_reversed_and_tied(self):
        self.assertEqual(calculate_pr_auc([0, 0, 1, 1], [0, 1, 2, 3]), 1)
        self.assertAlmostEqual(calculate_pr_auc([1, 0, 0], [0, 1, 2]), 1 / 3)
        self.assertAlmostEqual(calculate_pr_auc([0, 0, 0, 1], [3, 3, 3, 3]), .25)

    def test_single_class_ap_is_undefined(self):
        for high in ([0, 0], [1, 1], [1]):
            self.assertTrue(np.isnan(calculate_pr_auc(high, np.ones(len(high)))))

    def test_invalid_inputs_rejected(self):
        for truth, pred in [([], []), ([1], [1, 2]), ([np.nan], [2]),
                            ([1], [np.inf]), ([[1]], [2]), (["bad"], [2])]:
            with self.subTest(truth=truth, pred=pred), self.assertRaises(ValueError):
                calculate_mae(truth, pred)
        for high in ([0, 2], [0, .5], [1, np.nan]):
            with self.subTest(high=high), self.assertRaises(ValueError):
                calculate_pr_auc(high, [0, 1])
        with self.assertRaises(ValueError):
            score_predictions([1, 2], [1], [1, 2], y_score=[0])

    def test_score_predictions_matches_shared_names_and_ranking(self):
        result = score_predictions([1, 2, 3, 4], [0, 0, 0, 1], [2, 2, 2, 2])
        self.assertEqual(set(result), {"mae", "rmse", "spearman", "pr_auc_ap"})
        self.assertEqual(result["pr_auc_ap"], .25)
        self.assertTrue(np.isnan(result["spearman"]))
        alternate = score_predictions([1, 2, 3, 4], [0, 0, 0, 1], [2, 2, 2, 2],
                                      y_score=[0, .1, .2, .9])
        self.assertEqual(alternate["pr_auc_ap"], 1)
        self.assertEqual(alternate["mae"], result["mae"])


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.base, self.candidate = predictions()

    def test_row_order_and_blank_reader(self):
        shuffled = self.candidate.sample(frac=1, random_state=12).assign(reader="")
        aligned = align_predictions(self.base, shuffled)
        self.assertEqual(len(aligned), len(self.base))
        self.assertTrue(aligned.reader.eq("").all())
        np.testing.assert_allclose(aligned.y_pred_candidate, aligned.y_true + .25)

    def test_reject_duplicate_and_missing_rows(self):
        for bad in [pd.concat([self.candidate, self.candidate.iloc[[0]]]), self.candidate.iloc[1:]]:
            with self.assertRaises(ValueError):
                align_predictions(self.base, bad)
        with self.assertRaises(ValueError):
            align_predictions(self.base, self.candidate.drop(columns="D_high"))

    def test_reject_mismatched_metadata_and_targets(self):
        for field, value in [("y_true", 100), ("D_high", 1), ("source_record_group", 99),
                             ("outer_fold", 3), ("seed", 50)]:
            bad = self.candidate.copy()
            bad.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                align_predictions(self.base, bad)
        with self.assertRaises(ValueError):
            align_predictions(self.base, self.candidate.assign(scenario="B", reader="doctor1"))

    def test_reject_group_split_even_when_both_models_match(self):
        base, candidate = self.base.copy(), self.candidate.copy()
        base.loc[0, "outer_fold"] = candidate.loc[0, "outer_fold"] = 3
        with self.assertRaisesRegex(ValueError, "multiple test folds"):
            align_predictions(base, candidate)

    def test_reject_mixed_models_and_invalid_reader(self):
        bad = self.candidate.copy()
        bad.loc[0, "model"] = "RF"
        with self.assertRaises(ValueError):
            align_predictions(self.base, bad)
        with self.assertRaises(ValueError):
            align_predictions(self.base, self.candidate.assign(scenario="B"))
        with self.assertRaises(ValueError):
            align_predictions(self.base, self.candidate.assign(reader="doctor1"))

    def test_scenario_b_matches_within_reader_only(self):
        base = self.base.assign(scenario="B", reader="doctor1", target="D_B")
        candidate = self.candidate.assign(scenario="B", reader="doctor1", target="D_B")
        self.assertEqual(len(align_predictions(base, candidate)), len(base))
        with self.assertRaises(ValueError):
            align_predictions(base, candidate.assign(reader="doctor2"))


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.base, self.candidate = predictions()

    def test_weighted_ap_matches_explicit_resampling(self):
        labels = np.array([0, 1, 1, 0, 1])
        scores = np.array([2., 2., 1., 0., 1.])
        weights = np.array([[2, 1, 3, 0, 0], [0, 0, 0, 4, 0], [0, 0, 0, 0, 0],
                            [1, 0, 0, 1, 2], [0, 3, 0, 0, 0]])
        expected = []
        for w in weights:
            high, pred = np.repeat(labels, w), np.repeat(scores, w)
            expected.append(average_precision_score(high, pred) if len(np.unique(high)) == 2 else np.nan)
        np.testing.assert_allclose(_weighted_ap(weights, labels, scores), expected, equal_nan=True)

    def test_group_draws_match_independent_manual_reference(self):
        metrics = ("mae", "rmse", "spearman", "pr_auc_ap")
        _, actual = paired_group_bootstrap(self.base, self.candidate, n_boot=20,
                                            seed=11, metrics=metrics, min_valid_fraction=.5)
        rng = np.random.default_rng(11)
        groups = sorted(self.base.source_record_group.unique())
        for i in range(20):
            sampled = rng.choice(groups, size=len(groups), replace=True)
            for table, suffix in [(self.base, "baseline"), (self.candidate, "candidate")]:
                scores = []
                for _, fold in table.groupby(["repeat", "outer_fold"]):
                    expanded = pd.concat([fold[fold.source_record_group.eq(g)] for g in sampled])
                    scores.append(score_predictions(expanded.y_true, expanded.D_high, expanded.y_pred,
                                                     y_score=expanded.y_score) if len(expanded) else
                                  {name: np.nan for name in metrics})
                for name in metrics:
                    expected = np.mean([s[name] for s in scores])
                    np.testing.assert_allclose(actual.loc[i, f"{name}_{suffix}"], expected, equal_nan=True)

    def test_identical_predictions_zero_difference_and_ci(self):
        identical = self.base.assign(model="M1")
        summary, draws = paired_group_bootstrap(self.base, identical, n_boot=2000, seed=42)
        self.assertEqual(len(draws), 2000)
        self.assertTrue(summary.ci_available.all())
        self.assertTrue(summary.n_outer_folds.eq(4).all())
        self.assertTrue(summary.n_groups.eq(8).all())
        np.testing.assert_allclose(summary[["difference", "difference_ci_low", "difference_ci_high"]], 0)

    def test_deterministic_batch_and_row_order(self):
        a, x = paired_group_bootstrap(self.base, self.candidate, n_boot=60, seed=7, batch_size=1)
        b, y = paired_group_bootstrap(self.base.sample(frac=1, random_state=8), self.candidate,
                                      n_boot=60, seed=7, batch_size=13)
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)
        pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-12, atol=1e-12)
        self.assertLess(a.loc[a.metric.eq("mae"), "difference"].iloc[0], 0)
        self.assertGreater(a.loc[a.metric.eq("pr_auc_ap"), "difference"].iloc[0], 0)

    def test_undefined_draws_not_replaced_and_no_ci(self):
        a = self.base.assign(D_high=0)
        b = self.candidate.assign(D_high=0)
        summary, draws = paired_group_bootstrap(a, b, n_boot=30)
        ap = summary.set_index("metric").loc["pr_auc_ap"]
        self.assertEqual(ap.n_valid, 0)
        self.assertFalse(ap.ci_available)
        self.assertTrue(np.isnan(ap.difference_ci_low))
        self.assertTrue(draws.pr_auc_ap_difference.isna().all())

    def test_invalid_bootstrap_parameters(self):
        for kwargs in [dict(n_boot=1), dict(batch_size=0), dict(confidence=1),
                       dict(min_valid_fraction=0), dict(metrics=("unknown",))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                paired_group_bootstrap(self.base, self.candidate, **kwargs)


if __name__ == "__main__":
    unittest.main()
