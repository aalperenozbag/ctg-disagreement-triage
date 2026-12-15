"""Tests for Turn 2 validation, model selection, and held-out predictions."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.mine_feasibility import (
    MODELS, TEST_KEY, compute_fold_metrics, decision, expected_test_rows,
    validate_predictions, verify_input_hashes, verify_saved_metrics,
)
from src.mine_linear_models import (
    ALPHAS, high_labels, make_pipeline_for, predict_raters, run_outer_fold,
    tune_alpha,
)


def fixture():
    """Balanced synthetic groups; each inner fold spans the full target range."""
    n = 36
    index = pd.Index(np.arange(n), name='sequence_id')
    signal = np.tile(np.arange(12, dtype=float), 3)
    features = pd.DataFrame({'fhr_std': signal, 'ua_std': signal**2}, index=index)
    features.loc[0, 'ua_std'] = np.nan
    targets = pd.DataFrame({'doctor1': 70+signal, 'doctor2': 70-signal,
                            'doctor3': 70+2*signal}, index=index)
    targets['D_SD'] = targets.std(axis=1, ddof=1)
    fold = pd.DataFrame(dict(sequence_id=index,source_record_group=index,repeat=1,
                             outer_fold=1,seed=42,outer_role='train',
                             inner_fold=pd.array(np.repeat([1,2,3],12),dtype='Int64')))
    # Each of the three inner folds retains ten training rows; six test rows.
    held_out = np.array([2, 10, 14, 22, 26, 34])
    fold.loc[held_out,'outer_role'] = 'test'
    fold.loc[held_out,'inner_fold'] = pd.NA
    return fold,targets,features


def prediction_fixture():
    fold, targets, _ = fixture()
    expected = expected_test_rows(fold,targets)
    predictions = pd.concat([expected.assign(model=m,scenario='A',reader='',target='D_SD',
                             y_pred=expected.y_true+.5,y_score=expected.y_true+.5)
                             for m in MODELS],ignore_index=True)
    return predictions,expected


class LinearTests(unittest.TestCase):
    def test_cutoff_is_training_only_and_ties_positive(self):
        train = [0,1,2,3,4,5]
        a,b,cutoff = high_labels(train,[3,4,100])
        self.assertEqual(cutoff,4.)
        np.testing.assert_array_equal(a,[0,0,0,0,1,1])
        np.testing.assert_array_equal(b,[0,1,1])
        self.assertEqual(high_labels(train,[0,1,2])[2],cutoff)

    def test_nonfinite_or_negative_targets_rejected(self):
        for bad in ([np.nan],[-1],[],[[1]]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                high_labels([1,2],bad)

    def test_alpha_mapping_and_pipeline(self):
        for alpha in ALPHAS:
            ridge = make_pipeline_for('ridge',alpha,42)
            logistic = make_pipeline_for('logistic',alpha,42)
            self.assertEqual(ridge[-1].alpha,alpha)
            self.assertEqual(logistic[-1].C,1/alpha)
            self.assertEqual(ridge[0].strategy,'median')
            self.assertTrue(ridge[0].keep_empty_features)
        with self.assertRaises(ValueError):
            make_pipeline_for('ridge',999,42)

    def test_inner_thresholds_and_grid_are_exact(self):
        fold,targets,features = fixture()
        train = fold[fold.outer_role.eq('train')].set_index('sequence_id')
        y = targets.loc[train.index,'D_SD']
        alpha, grid = tune_alpha('logistic',features.loc[train.index],y,train.inner_fold,
                                 train.source_record_group,42)
        self.assertIn(alpha,ALPHAS)
        self.assertEqual(len(grid),12)
        self.assertEqual(grid.selected.sum(),3)
        for inner,g in grid.groupby('inner_fold'):
            expected = y.loc[~train.inner_fold.eq(inner)].quantile(.8)
            np.testing.assert_allclose(g.inner_cutoff,expected)

    def test_inner_overlap_is_rejected(self):
        fold,targets,features = fixture()
        train = fold[fold.outer_role.eq('train')].set_index('sequence_id')
        groups = train.source_record_group.copy()
        groups.iloc[-1] = groups.iloc[0]
        with self.assertRaisesRegex(ValueError,'Inner group overlap'):
            tune_alpha('ridge',features.loc[train.index],targets.loc[train.index,'D_SD'],
                       train.inner_fold,groups,42)

    def test_misaligned_inner_indices_are_rejected(self):
        fold,targets,features = fixture()
        train = fold[fold.outer_role.eq('train')].set_index('sequence_id')
        with self.assertRaisesRegex(ValueError,'not aligned'):
            tune_alpha('ridge',features.loc[train.index],targets.loc[train.index,'D_SD'].iloc[::-1],
                       train.inner_fold,train.source_record_group,42)

    def test_single_class_inner_validation_is_rejected(self):
        fold,targets,features = fixture()
        train = fold[fold.outer_role.eq('train')].set_index('sequence_id')
        y = pd.Series(np.ones(len(train)),index=train.index)
        with self.assertRaisesRegex(ValueError,'Single-class'):
            tune_alpha('logistic',features.loc[train.index],y,train.inner_fold,train.source_record_group,42)

    def test_rater_sample_sd(self):
        np.testing.assert_allclose(predict_raters([[10,20,30],[40,40,40]]),[10,0])
        with self.assertRaises(ValueError):
            predict_raters([[10,20]])
        with self.assertRaises(ValueError):
            predict_raters([[1,np.nan,3]])

    def test_outer_group_overlap_is_rejected(self):
        fold,targets,features = fixture()
        fold.loc[2,'source_record_group'] = fold.loc[0,'source_record_group']
        with self.assertRaisesRegex(ValueError,'Outer train/test overlap'):
            run_outer_fold(fold,targets,features)

    def test_prediction_schema_and_test_target_invariance(self):
        fold,targets,features = fixture()
        p,m,s = run_outer_fold(fold,targets,features)
        ids = fold.loc[fold.outer_role.eq('test'),'sequence_id']
        changed = targets.copy()
        changed.loc[ids,['doctor1','doctor2','doctor3','D_SD']] += 50
        p2,m2,s2 = run_outer_fold(fold,changed,features)
        np.testing.assert_allclose(p.y_pred,p2.y_pred)
        self.assertEqual(m.settings.tolist(),m2.settings.tolist())
        pd.testing.assert_frame_equal(s,s2)
        self.assertEqual(len(p),3*len(ids))
        self.assertEqual(len(s),60)
        for _,g in p.groupby('model'):
            self.assertEqual(set(g.sequence_id),set(ids))
        log = p[p.model.eq('Logistic')]
        self.assertTrue(log.y_score.between(0,1).all())
        np.testing.assert_allclose(log.y_score,log.probability)
        np.testing.assert_array_equal(log.y_true,log.D_high)
        self.assertTrue(m.loc[m.model.eq('Logistic'),'mae'].isna().all())
        rater = p[p.model.eq('Ridge_Raters')]
        np.testing.assert_allclose(rater.S5,rater[['predicted_doctor1','predicted_doctor2','predicted_doctor3']].std(axis=1,ddof=1))
        np.testing.assert_allclose(rater.y_pred,rater.S5)


class FeasibilityValidationTests(unittest.TestCase):
    def test_expected_labels_and_coverage(self):
        p,e = prediction_fixture()
        checked = validate_predictions(p,e)
        self.assertEqual(len(checked),len(p))
        self.assertEqual(len(compute_fold_metrics(checked)),5)

    def test_missing_or_duplicate_predictions_rejected(self):
        p,e = prediction_fixture()
        for bad in (p.iloc[1:],pd.concat([p,p.iloc[[0]]],ignore_index=True)):
            with self.assertRaises(ValueError):
                validate_predictions(bad,e)

    def test_wrong_labels_and_groups_rejected(self):
        p,e = prediction_fixture()
        for name in ('D_high','source_record_group','y_true','seed'):
            bad = p.copy()
            bad.loc[0,name] += 1
            with self.subTest(name=name),self.assertRaises(ValueError):
                validate_predictions(bad,e)

    def test_ranking_score_mismatch_rejected(self):
        p,e = prediction_fixture()
        p.loc[0,'y_score'] += .1
        with self.assertRaises(ValueError):
            validate_predictions(p,e)

    def test_saved_metrics_mismatch_rejected(self):
        p,e = prediction_fixture()
        m = compute_fold_metrics(validate_predictions(p,e))
        verify_saved_metrics(m,m.copy())
        wrong = m.copy()
        wrong.loc[0,'mae'] += .1
        with self.assertRaises(ValueError):
            verify_saved_metrics(m,wrong)

    def test_rule_requires_both_correct_direction_intervals(self):
        rows = pd.DataFrame([dict(metric='mae',difference=-1,difference_ci_low=-2,difference_ci_high=-.5,ci_available=True),
                             dict(metric='pr_auc_ap',difference=.2,difference_ci_low=.1,difference_ci_high=.3,ci_available=True)])
        self.assertTrue(decision(rows)['statistical_rule_pass'])
        self.assertFalse(decision(rows)['supervisor_approval'])
        rows.loc[1,'difference_ci_low'] = -.01
        self.assertFalse(decision(rows)['statistical_rule_pass'])
        rows.loc[1,'difference_ci_low'] = .1
        rows.loc[0,'ci_available'] = False
        self.assertFalse(decision(rows)['statistical_rule_pass'])

    def test_only_proven_line_ending_changes_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            args = SimpleNamespace(**{name:path/name for name in ('workbook','folds','targets','features','config')})
            hashes = {}
            for name,p in vars(args).items():
                data = b'a\nb\n'
                p.write_bytes(data)
                original = b'a\r\nb\r\n' if name=='folds' else data
                hashes[name] = hashlib.sha256(original).hexdigest()
            _,modes = verify_input_hashes(args,hashes)
            self.assertEqual(modes['folds'],'line-ending-only: CRLF')
            args.folds.write_bytes(b'a\nc\n')
            with self.assertRaises(ValueError):
                verify_input_hashes(args,hashes)


if __name__=='__main__':
    unittest.main()
