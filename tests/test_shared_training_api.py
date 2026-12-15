import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from src.split_data import KEYS, build_folds
from src.train import MODEL_PREDICTION_COLUMNS, run_grouped_model


class SharedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = pd.DataFrame({
            "sequence_id": range(24), "source_record_group": np.repeat(range(12), 2),
            "D_SD": np.arange(24, dtype=float),
        })
        cls.folds = build_folds(cls.targets[KEYS])

    def test_rf_pipeline_keeps_test_labels_outside_the_adapter(self):
        features = self.targets.set_index("sequence_id")[[]].assign(fhr_mean=np.arange(24, dtype=float))
        features.loc[8, "fhr_mean"] = np.nan

        def rf_adapter(fold):
            self.assertTrue(fold.train_y.index.intersection(fold.test_ids).empty)
            self.assertEqual(set(fold.inner_folds), {1, 2, 3})
            self.assertEqual(fold.high_cutoff, fold.train_y.quantile(0.8))
            pipeline = make_pipeline(SimpleImputer(), RandomForestRegressor(n_estimators=3, random_state=fold.seed))
            pipeline.fit(features.loc[fold.train_y.index], fold.train_y)
            ids = fold.test_ids[::-1]
            return pd.DataFrame({"y_pred": pipeline.predict(features.loc[ids])}, index=ids)

        predictions, metrics = run_grouped_model(self.folds, self.targets, rf_adapter, model="RF")
        self.assertEqual(list(predictions), MODEL_PREDICTION_COLUMNS)
        self.assertEqual(len(predictions), 72)
        self.assertEqual(len(metrics), 15)
        self.assertFalse(predictions.duplicated(["repeat", "sequence_id"]).any())
        np.testing.assert_array_equal(predictions.y_true, predictions.sequence_id)
        np.testing.assert_array_equal(predictions.y_score, predictions.y_pred)

    def test_pilot_checks_returned_ids_and_preserves_a_separate_ranking_score(self):
        def adapter(fold):
            return pd.DataFrame({"y_pred": 0.0, "y_score": 1.0}, index=fold.test_ids)

        predictions, metrics = run_grouped_model(
            self.folds, self.targets, adapter, model="CNN", only_folds={(1, 1)},
        )
        self.assertEqual(len(metrics), 1)
        self.assertTrue(predictions.y_score.eq(1).all())
        with self.assertRaisesRegex(ValueError, "exactly one prediction"):
            run_grouped_model(
                self.folds, self.targets, lambda fold: adapter(fold).iloc[:-1], model="CNN", only_folds={(1, 1)},
            )
