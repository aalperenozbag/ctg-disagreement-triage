"""Cross-check the published Scenario B report against each team's submissions."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.budget_metrics import BUDGETS, budget_to_k, top_k_indices
from src.stage7_report import (
    FOLD, LINEAR, MATCH, REPORT, ROOT, SCORES, TEAM_B, TARGETS_PATH, reference, team_b,
)
from src.stage7_xgb import FOLDS_PATH


class Turn4HandoffTests(unittest.TestCase):
    def test_official_reader_loader_rejects_swapped_rf(self):
        folds = pd.read_csv(FOLDS_PATH, dtype={"inner_fold": "Int64"})
        targets = pd.read_csv(TARGETS_PATH)
        expected = reference(folds, targets, "doctor1")
        swapped = TEAM_B.parent / "ceyda-rf-scenario-b-doctor2"
        with patch("src.stage7_report.b_folder", return_value=swapped):
            with self.assertRaisesRegex(ValueError, "Invalid run metadata for doctor1 RF"):
                team_b("doctor1", folds, targets, expected)

    def test_ranked_selections_match_shared_budget_policy(self):
        for reader in SCORES:
            data = pd.read_csv(REPORT / f"B-{reader}/budget_inputs.csv.gz", float_precision="round_trip")
            for _, fold in data.groupby(FOLD):
                for strategy in ("S1", "S2", "S3", "S4", "S5", "oracle"):
                    ranks = fold[strategy + "_rank"].to_numpy()
                    np.testing.assert_array_equal(np.sort(ranks), np.arange(1, len(fold) + 1))
                    for percent in BUDGETS:
                        k = budget_to_k(len(fold), percent)
                        selected = top_k_indices(fold[strategy], fold.sequence_id, k)
                        np.testing.assert_array_equal(ranks[selected], np.arange(1, k + 1))

    def test_all_rotations_complete(self):
        expected = {"XGBoost", "RF", "CNN", *LINEAR}
        coverage = pd.read_csv(REPORT / "coverage.csv")
        for reader in SCORES:
            label = f"B-{reader}"
            rows = coverage[coverage.rotation == label].set_index("model")
            self.assertEqual(set(rows.index), expected)
            self.assertTrue(rows.index.is_unique)
            self.assertTrue(rows.rows.eq(11103).all())
            self.assertEqual(rows.loc["XGBoost", "source"], "stage7")
            self.assertTrue(rows.drop("XGBoost").source.eq("team").all())
            metrics = pd.read_csv(REPORT / label / "validated_metrics.csv")
            self.assertEqual(set(metrics.model), expected)
            self.assertEqual(len(metrics), 90)
            self.assertFalse(metrics.duplicated(["model", *FOLD]).any())
            for _, group in metrics.groupby("model"):
                self.assertEqual(set(zip(group.repeat, group.outer_fold)),
                                 {(r, f) for r in range(1, 4) for f in range(1, 6)})

    def test_reader_statistics_and_intervals(self):
        external = ROOT / "reports/scenario_b_validation"
        linear = pd.read_csv(TEAM_B / "model_summary.csv")
        signals = pd.read_csv(external / "model_results.csv")
        mean = pd.read_csv(REPORT / "B-reader-mean.csv").set_index("model")
        self.assertTrue(mean.readers.eq(3).all())
        tables = {}
        metrics = ["mae", "rmse", "spearman", "pr_auc_ap"]
        for reader in SCORES:
            path = REPORT / f"B-{reader}"
            table = pd.read_csv(path / "table2.csv").set_index("model")
            tables[reader] = table
            self.assertTrue(table.folds.eq(15).all())
            self.assertTrue(table.pr_auc_ap_valid.eq(2000).all())
            for row in signals[signals.reader == reader].itertuples():
                for m in metrics:
                    for suffix, original in [("mean", "mean"), ("sd", "std")]:
                        self.assertAlmostEqual(table.loc[row.model, f"{m}_{suffix}"],
                                               getattr(row, f"{m}_{original}"))
            brier = pd.read_csv(path / "brier.csv").brier
            submitted = linear[(linear.reader == reader) & (linear.model == "Logistic")]
            self.assertAlmostEqual(brier.mean(), submitted.brier_mean.item())
        for m in metrics:
            col = m + "_mean"
            expected = pd.concat(tables).groupby(level=1)[col].mean()
            pd.testing.assert_series_equal(mean[col].sort_index(), expected.sort_index())
        tables["reader_mean"] = mean
        for _, row in linear.iterrows():
            actual = tables[row.reader].loc[row.model]
            for m in metrics:
                for suffix in ("mean", "sd", "low", "high", "valid"):
                    col = f"{m}_{suffix}"
                    np.testing.assert_allclose(actual[col], row[col], atol=1e-9, equal_nan=True)

    def test_budget_and_calibration_match_official_predictions(self):
        y = pd.read_csv(TARGETS_PATH).set_index("sequence_id")
        for reader in SCORES:
            label = f"B-{reader}"
            raw = pd.read_csv(TEAM_B / label / "predictions.csv.gz")
            for model, file, key, source in [
                ("Ridge_Raters", "budget_inputs", "S5", "S5_source"),
                ("Logistic", "probability", "probability", "source"),
            ]:
                pred = raw[raw.model == model].set_index(MATCH).sort_index()
                report = pd.read_csv(REPORT / label / (file + ".csv.gz")).set_index(MATCH).sort_index()
                pd.testing.assert_index_equal(report.index, pred.index)
                self.assertTrue(report[source].eq("team").all())
                self.assertTrue(report.reader.eq(reader).all())
                np.testing.assert_array_equal(report.D_high, pred.D_high)
                np.testing.assert_allclose(report[key], pred[key], rtol=0, atol=1e-12)
                if key == "S5":
                    known = y.loc[pred.index.get_level_values("sequence_id"), reader].to_numpy()
                    other = pred[[f"predicted_{d}" for d in SCORES if d != reader]].to_numpy()
                    np.testing.assert_allclose(report.S5, np.abs(other - known[:, None]).mean(axis=1))
                    np.testing.assert_allclose(report.oracle, pred.y_true)
