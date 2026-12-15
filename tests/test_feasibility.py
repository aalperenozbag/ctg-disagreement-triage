import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.feasibility import predict_k2, score_predictions
from src.train import select_signal_features


class FeasibilityTests(unittest.TestCase):
    def test_only_reviewed_signal_columns_enter_the_model(self):
        table = pd.DataFrame({"sequence_id": [1], "source_record_group": [2], "fhr_mean": [120]})
        actual = select_signal_features(table, ["fhr_mean"])
        self.assertEqual(list(actual.columns), ["fhr_mean"])
        for extra in ("doctor_score_std", "D_SD", "benchmark_split", "fhr_unreviewed"):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "Unexpected"):
                select_signal_features(table.assign(**{extra: [1]}), ["fhr_mean"])
        with self.assertRaisesRegex(ValueError, "Only named"):
            select_signal_features(table, ["sequence_id", "fhr_mean"])

    def test_k2_never_predicts_a_row_seen_by_its_mean_model(self):
        class TrackingRegressor:
            def fit(self, features, target):
                self.training_ids = set(features.index)

            def predict(self, features):
                if self.training_ids.intersection(features.index):
                    raise AssertionError("Prediction rows overlap training rows")
                return features["fhr_mean"].to_numpy()

        train = pd.DataFrame({"fhr_mean": [1, 2, 3, 4, 5, 6]})
        test = pd.DataFrame({"fhr_mean": [7, 8]}, index=[7, 8])
        targets = pd.DataFrame({"doctoravg": train["fhr_mean"], "D_SD": train["fhr_mean"] ** 2})
        inner = pd.Series([1, 1, 2, 2, 3, 3])
        with patch("src.feasibility.make_xgb", side_effect=lambda *args: TrackingRegressor()) as factory:
            pred, means = predict_k2(train, test, targets, inner, {"pilot": {}, "k2_trees": 1}, 42, 1)
        self.assertEqual(factory.call_count, 4)
        np.testing.assert_allclose(means, [7, 8])
        np.testing.assert_allclose(pred, [49, 64])

    def test_constant_score_and_single_class_metrics(self):
        scores = score_predictions([1, 2, 3, 4], [0, 0, 0, 1], [2, 2, 2, 2])
        self.assertEqual(scores["pr_auc_ap"], 0.25)
        self.assertTrue(np.isnan(scores["spearman"]))
        scores = score_predictions([1, 2], [1, 1], [1, 2])
        self.assertTrue(np.isnan(scores["pr_auc_ap"]))
