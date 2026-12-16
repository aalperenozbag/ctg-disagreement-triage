"""Verify the published A handoff against the three tracked submissions."""
import unittest

import numpy as np
import pandas as pd

from src.stage7_report import BASELINES, LINEAR, MATCH, OUT, REPORT, ROOT
from src.budget_metrics import BUDGETS, budget_to_k


class Turn3TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = pd.read_csv(REPORT / "A/table2.csv").set_index("model")
        cls.mine = OUT.parent / "mine-linear-models"

    def test_complete_coverage(self):
        expected = set(BASELINES + LINEAR + ["RF", "CNN", "XGBoost"])
        coverage = pd.read_csv(REPORT / "coverage.csv").query("rotation == 'A'")
        self.assertEqual(set(coverage.model), expected)
        self.assertEqual(len(coverage), len(expected))
        self.assertTrue(coverage.rows.eq(11103).all())
        self.assertEqual(set(self.table.index), expected)
        self.assertTrue(self.table.index.is_unique)
        self.assertTrue(self.table.folds.eq(15).all())
        self.assertTrue(self.table.loc[LINEAR + ["RF", "CNN"], "source"].eq("team").all())
        scores = pd.read_csv(REPORT / "A/validated_metrics.csv")
        self.assertEqual(len(scores), 15 * len(expected))
        self.assertFalse(scores.duplicated(["model", "repeat", "outer_fold"]).any())

    def test_published_intervals_match_team(self):
        ceyda = pd.read_csv(ROOT / "reports/scenario_a_model_comparison/table2_rf_cnn.csv")
        for name, row in ceyda.set_index("model").iterrows():
            np.testing.assert_allclose(self.table.loc[name].drop("source").astype(float),
                                       row.drop("source").astype(float))
        mine = pd.read_csv(self.mine / "model_confidence_intervals.csv")
        for row in mine.itertuples():
            if row.metric == "brier":
                self.assertAlmostEqual(pd.read_csv(REPORT / "A/brier.csv").brier.mean(), row.estimate)
                continue
            values = self.table.loc[row.model]
            np.testing.assert_allclose(
                [values[row.metric + suffix] for suffix in ("_mean", "_low", "_high", "_valid")],
                [row.estimate, row.ci_low, row.ci_high, row.n_valid])

    def test_s0_weights_match_review_capacity_in_all_rotations(self):
        for rotation in ("A", "B-doctor1", "B-doctor2", "B-doctor3"):
            data = pd.read_csv(REPORT / rotation / "budget_inputs.csv.gz")
            groups = data.groupby(["repeat", "outer_fold"])
            self.assertEqual(groups.ngroups, 15)
            for key, fold in groups:
                with self.subTest(rotation=rotation, fold=key):
                    for b in BUDGETS:
                        self.assertAlmostEqual(fold[f"S0_p{b}"].sum(), budget_to_k(len(fold), b))

    def test_s5_and_probability_are_team_predictions(self):
        mine = pd.read_csv(self.mine / "predictions.csv.gz")
        for file, model, col, source in [
            ("budget_inputs", "Ridge_Raters", "S5", "S5_source"),
            ("probability", "Logistic", "probability", "source"),
        ]:
            published = pd.read_csv(REPORT / "A" / (file + ".csv.gz"))
            self.assertEqual(set(published[source]), {"team"})
            expected = mine[mine.model == model].set_index(MATCH).sort_index()
            actual = published.set_index(MATCH).sort_index()
            pd.testing.assert_index_equal(actual.index, expected.index)
            np.testing.assert_allclose(actual[col], expected[col], atol=1e-12, rtol=0)
