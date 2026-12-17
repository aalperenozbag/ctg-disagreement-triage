import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluation_metrics import score_predictions
from src.split_data import build_folds
from src.stage7_table import (
    BUDGETS, MATCH, budget_inputs, random_selection, reference, resampled_metrics, validate,
)
from src.stage7_xgb import SCORES, fit_models, rotation
from src.stage7_report import OUT, REPORT
from src.stage7_xgb import FOLDS_PATH, TARGETS_PATH
from src.train import FoldContext


class Stage7Tests(unittest.TestCase):
    def setUp(self):
        ids = pd.Index(range(24), name="sequence_id")
        self.X = pd.DataFrame(dict(fhr_missing_ratio=.1, ua_missing_ratio=.2), index=ids)
        self.t = pd.DataFrame(dict(doctor1=10, doctor2=20, doctor3=40), index=ids)
        self.t["D_SD"] = self.t[SCORES].std(axis=1)
        self.t["source_record_group"] = ids // 2

    def test_only_first_reader_is_visible(self):
        for reader, expected in zip(SCORES, (20., 15., 25.)):
            x, target, y = rotation(self.X, self.t, reader)
            self.assertEqual(list(x), [*self.X, reader])
            self.assertEqual(target, "D_B_" + reader)
            np.testing.assert_allclose(y, expected)
            changed = self.t.copy()
            changed[[r for r in SCORES if r != reader]] = 99.
            pd.testing.assert_frame_equal(x, rotation(self.X, changed, reader)[0])
        self.assertEqual(list(rotation(self.X, self.t, "")[0]), list(self.X))
        with self.assertRaises(ValueError):
            rotation(self.X.assign(doctoravg=0), self.t, "doctor1")

    def test_members_train_only_on_outer_train(self):
        train = self.X.index[:18]
        test = self.X.index[18:]
        fold = FoldContext(1, 1, 42, self.t.D_SD.loc[train],
                           pd.Series(np.tile([1, 2, 3], 6), index=train), test, 5.)
        calls = []

        class Spy:
            def __init__(self, params, config, seed, trees, threads):
                self.seed = seed

            def fit(self, x, y):
                calls.append((list(x.index), list(y.index), self.seed))

            def predict(self, x):
                return np.full(len(x), self.seed)

        config = dict(learning_rates=[.03, .1], max_depths=[3, 5, 7], pilot={}, k2_trees=100)
        with patch("src.stage7_xgb.make_xgb", Spy), patch(
            "src.stage7_xgb.tune_xgb", return_value=({}, 5, 1.)
        ) as tune:
            result, _, _ = fit_models(fold, self.X, self.t.doctor1.loc[train], config, 1)
        self.assertEqual(len(tune.call_args.args[3]), 6)
        self.assertEqual(calls, [(list(train), list(train), i) for i in (42,42,43,44,45,46)])
        np.testing.assert_allclose(result.S2, 2.5)
        np.testing.assert_allclose(result.S1, -34)
        np.testing.assert_allclose(result.S3, 15)
        self.assertTrue(result.index.equals(test))

    def test_s1_ignores_held_out_means(self):
        t = self.t.reset_index().assign(doctoravg=np.arange(24, dtype=float))
        folds = build_folds(t[["sequence_id", "source_record_group"]])
        subset = folds.query("repeat == 1 and outer_fold == 1")
        train = subset.query("outer_role == 'train'").sequence_id
        center = t.loc[t.sequence_id.isin(train), "doctoravg"].median()
        t.loc[~t.sequence_id.isin(train), "doctoravg"] = 100.
        np.testing.assert_allclose(reference(subset, t, "").s1_center, center)

    def test_published_s1_uses_training_medians_and_id_ties(self):
        means = pd.read_csv(TARGETS_PATH).set_index("sequence_id").doctoravg
        folds = pd.read_csv(FOLDS_PATH)
        centers = pd.read_csv(REPORT / "s1_centers.csv").set_index(["repeat", "outer_fold"])
        self.assertEqual(len(centers), 15)
        for label in ["A", *["B-" + reader for reader in SCORES]]:
            raw = pd.read_csv(OUT / label / "predictions.csv.gz", float_precision="round_trip")
            scores = pd.read_csv(REPORT / label / "budget_inputs.csv.gz", float_precision="round_trip")
            rows = raw.merge(scores, on=MATCH, validate="1:1", suffixes=("_raw", ""))
            self.assertEqual(len(rows), 11103)
            for key, group in rows.groupby(["repeat", "outer_fold"]):
                train = folds[(folds.repeat == key[0]) & (folds.outer_fold == key[1])
                              & (folds.outer_role == "train")]
                center = np.median(means.loc[train.sequence_id])
                self.assertAlmostEqual(centers.loc[key, "s1_center"], center)
                distance = np.abs(group.predicted_doctoravg.to_numpy() - center)
                np.testing.assert_allclose(group.S1_raw, -distance, rtol=0, atol=1e-12)
                np.testing.assert_array_equal(group.S1, group.S1_raw)
                order = np.lexsort((group.sequence_id.to_numpy(), distance))
                np.testing.assert_array_equal(group.S1_rank.to_numpy()[order], np.arange(1, len(group)+1))

    def test_weights_match_expanded_rows_including_ties(self):
        p = pd.DataFrame(dict(y_true=[1.,1.,3.,2.,4.], y_pred=[2.,2.,1.,3.,4.],
                              y_score=[1.,3.,3.,2.,1.], D_high=[0,0,1,0,1]))
        w = np.array([[2,0,3,1,1], [1,2,1,0,1]])
        for row, observed in zip(w, resampled_metrics(p, w)):
            q = p.loc[np.repeat(p.index, row)]
            expected = score_predictions(q.y_true, q.D_high, q.y_pred, y_score=q.y_score)
            np.testing.assert_allclose(observed, list(expected.values()), atol=1e-10)

    def test_s0_budget_and_reproducibility(self):
        probs = random_selection(23, [42,1,1])
        np.testing.assert_allclose(probs.sum(0), [1, 2, 3, 4, 6, 11])
        ten = BUDGETS.index(10)
        self.assertAlmostEqual(random_selection(955, 42)[:, ten].sum(), 95)
        np.testing.assert_allclose(random_selection(3, 42).sum(0), 1)
        np.testing.assert_array_equal(probs, random_selection(23, [42,1,1]))
        self.assertTrue((np.diff(probs, axis=1) >= 0).all())

    def test_s5_uses_predictions_and_only_known_reader(self):
        p = pd.DataFrame({k:[1] for k in MATCH}).assign(scenario="B", reader="doctor1",
            target="D_B_doctor1", D_high=0, y_true=99, S1=1, S2=2, S3=3, S4=4)
        r = p[MATCH].assign(predicted_doctor2=12, predicted_doctor3=6)
        out = budget_inputs(p, r, self.t.reset_index(), "doctor1")
        self.assertEqual(out.S5.iloc[0], 3)
        self.assertEqual(out.oracle.iloc[0], 99)
        self.assertNotIn("S5", budget_inputs(p, None, self.t.reset_index(), "doctor1"))

    def test_fold_local_tie_break_and_reference_only_oracle(self):
        p = pd.DataFrame({key: [1, 1, 1] for key in MATCH})
        p = p.assign(sequence_id=[3, 1, 2], outer_fold=[1, 1, 2], scenario="A", reader="",
                     target="D_SD", D_high=0, y_true=[4, 2, 1], S1=0., S2=0., S3=0., S4=0.)
        out = budget_inputs(p, None, self.t.reset_index(), "")
        self.assertEqual(list(out.S4_rank), [2, 1, 1])
        self.assertEqual(list(out.oracle_rank), [1, 2, 1])
        np.testing.assert_allclose(out.groupby("outer_fold").S0_p10.sum(), 1.)

    def test_b_uses_reader_training_target_with_positive_ties(self):
        t = self.t.reset_index().assign(D_B_doctor1=np.arange(24, dtype=float))
        f = build_folds(t[["sequence_id", "source_record_group"]])
        test = f.query("repeat == 1 and outer_fold == 1 and outer_role == 'test'")
        is_test = t.sequence_id.isin(test.sequence_id)
        cut = t.loc[~is_test, "D_B_doctor1"].quantile(.8)
        t.loc[is_test, "D_B_doctor1"] = cut
        ref = reference(f, t, "doctor1").query("repeat == 1 and outer_fold == 1")
        np.testing.assert_allclose(ref.cutoff, cut)
        self.assertTrue(ref.D_high.eq(1).all())

    def test_wrong_target_duplicate_missing_and_wrong_group_rejected(self):
        t = self.t.reset_index()
        f = build_folds(t[["sequence_id", "source_record_group"]])
        ref = reference(f, t, "")
        p = ref.assign(scenario="A", reader="", model="Ridge", target="D_SD", y_score=1., y_pred=1.)
        validate(p, ref, "")
        for bad in (p.iloc[:-1], pd.concat([p,p]), p.assign(source_record_group=-1),
                    p.assign(target="D_B_doctor3"), p.assign(reader="doctor2")):
            with self.assertRaises(ValueError):
                validate(bad, ref, "")
