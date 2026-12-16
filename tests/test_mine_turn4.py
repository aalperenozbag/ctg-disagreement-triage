"""Tests for Scenario B and fold-local sensitivity preparation."""
import unittest
import numpy as np
import pandas as pd
from src.mine_scenario_b import run_rotation_fold
from src.mine_sensitivity import prepare_split, diagnostics
from src.stage7_xgb import rotation
from src.budget_metrics import budget_curve
from test_mine_turn2 import fixture

READERS = ['doctor1','doctor2','doctor3']


def data():
    fold, targets, features = fixture()
    targets['source_record_group'] = targets.index
    for reader in READERS:
        targets['D_B_'+reader] = targets[READERS].drop(columns=reader).sub(targets[reader], axis=0).abs().mean(axis=1)
    return fold, targets, features


class ScenarioBTests(unittest.TestCase):
    def test_three_rotations_and_s5(self):
        fold, targets, features = data()
        for reader in READERS:
            p,m,s = run_rotation_fold(fold, targets, features, reader)
            self.assertEqual((len(p),len(m),len(s)), (18,3,48))
            self.assertEqual(set(p.reader),{reader})
            r = p[p.model.eq('Ridge_Raters')]
            first = r.sequence_id.map(targets[reader])
            others = ['predicted_'+d for d in READERS if d != reader]
            np.testing.assert_allclose(r[others].sub(first, axis=0).abs().mean(axis=1),r.S5)
            self.assertTrue(r['predicted_'+reader].isna().all())
            log = p[p.model.eq('Logistic')]
            self.assertTrue(log.probability.between(0,1).all())
            np.testing.assert_array_equal(log.y_true,log.D_high)
            self.assertTrue(m[m.model.eq('Logistic')].mae.isna().all())
            result = budget_curve(r.D_high,r.S5,r.sequence_id,r.y_true)
            self.assertEqual(len(result),6)

    def test_hidden_test_scores_do_not_change_predictions(self):
        fold, targets, features = data()
        reader = 'doctor1'
        p,m,s = run_rotation_fold(fold,targets,features,reader)
        changed = targets.copy()
        ids = fold.loc[fold.outer_role.eq('test'),'sequence_id']
        changed.loc[ids,'doctor2'] += 5
        changed.loc[ids,'doctor3'] -= 5
        for d in READERS:
            changed['D_B_'+d] = changed[READERS].drop(columns=d).sub(changed[d],axis=0).abs().mean(axis=1)
        q,n,t = run_rotation_fold(fold,changed,features,reader)
        np.testing.assert_allclose(p.y_pred,q.y_pred)
        pd.testing.assert_frame_equal(s,t)
        self.assertEqual(m.settings.tolist(),n.settings.tolist())
        self.assertFalse(np.allclose(p[p.model.eq('Ridge')].y_true,q[q.model.eq('Ridge')].y_true))

    def test_shared_db_representation_used_for_threshold_ties(self):
        fold, targets, features = data()
        reader = 'doctor3'
        train = fold[fold.outer_role.eq('train')].sequence_id
        test = fold[fold.outer_role.eq('test')].sequence_id
        name = 'D_B_'+reader
        # An equivalent CSV representation can differ by one floating-point ULP.
        cut = targets.loc[train, name].quantile(.8)
        targets.loc[test.iloc[targets.loc[test, name].sub(cut).abs().argmin()], name] = np.nextafter(
            targets.loc[test.iloc[targets.loc[test, name].sub(cut).abs().argmin()], name], -np.inf)
        p, m, _ = run_rotation_fold(fold, targets, features, reader)
        expected = targets.loc[test, name].ge(cut).astype(int)
        for _, rows in p.groupby('model'):
            np.testing.assert_array_equal(rows.D_high, expected)
        ridge = p[p.model.eq('Ridge')]
        np.testing.assert_array_equal(ridge.y_true, targets.loc[test, name])

    def test_wrong_db_rejected(self):
        fold, targets, features = data()
        targets['D_B_doctor1'] += 1
        with self.assertRaises(AssertionError):
            run_rotation_fold(fold, targets, features, 'doctor1')

    def test_group_overlap_rejected(self):
        fold, targets, features = data()
        fold.loc[2,'source_record_group'] = fold.loc[0,'source_record_group']
        with self.assertRaises(ValueError):
            run_rotation_fold(fold,targets,features,'doctor1')

    def test_first_reader_is_only_score_input(self):
        _, targets, features = data()
        for reader in READERS:
            x, name, y = rotation(features,targets,reader)
            self.assertEqual(list(x),[*features,reader])
            np.testing.assert_allclose(y,targets[name])


class SensitivityTests(unittest.TestCase):
    def setUp(self):
        self.fold,self.targets,_ = data()
        self.train = self.targets.loc[self.fold.loc[self.fold.outer_role.eq('train'),'sequence_id']]
        self.test = self.targets.loc[self.fold.loc[self.fold.outer_role.eq('test'),'sequence_id']]

    def test_train_only_bias_and_thresholds(self):
        a,b,bias,cuts = prepare_split(self.train,self.test)
        changed = self.test.copy()
        changed['doctor1'] += 3
        changed['D_SD'] = changed[READERS].std(axis=1, ddof=1)
        c,d,other,thresholds = prepare_split(self.train,changed)
        pd.testing.assert_frame_equal(a,c)
        pd.testing.assert_series_equal(bias,other)
        self.assertEqual(cuts,thresholds)
        self.assertFalse(np.allclose(b.D_adj,d.D_adj))

    def test_range_and_all_thresholds(self):
        a,b,bias,cuts = prepare_split(self.train,self.test)
        np.testing.assert_allclose(b.D_range,self.test[READERS].max(axis=1)-self.test[READERS].min(axis=1))
        np.testing.assert_allclose(b.D_adj,self.test[READERS].sub(bias,axis=1).std(axis=1,ddof=1))
        for name in ('D_SD','D_range','D_adj'):
            for q, cut in cuts[name].items():
                self.assertAlmostEqual(cut,a[name].quantile(q))
                label=f'{name}_high_{round((1-q)*100)}'
                np.testing.assert_array_equal(b[label],b[name].ge(cut).astype(int))

    def test_canonical_range_ties_are_preserved(self):
        train, test = self.train.copy(), self.test.copy()
        for rows in (train, test):
            rows['D_range'] = rows[READERS].max(axis=1)-rows[READERS].min(axis=1)
        test['D_range'] = np.nextafter(test.D_range, -np.inf)
        a, b, _, cuts = prepare_split(train, test)
        np.testing.assert_array_equal(b.D_range, test.D_range)
        for q, cutoff in cuts['D_range'].items():
            np.testing.assert_array_equal(b[f'D_range_high_{round((1-q)*100)}'], test.D_range.ge(cutoff))

    def test_stale_shared_target_rejected(self):
        changed = self.test.copy()
        changed['D_SD'] += 1
        with self.assertRaises(AssertionError):
            prepare_split(self.train, changed)

    def test_group_overlap_rejected(self):
        test = self.test.copy()
        test.iloc[0,test.columns.get_loc('source_record_group')] = self.train.source_record_group.iloc[0]
        with self.assertRaises(ValueError):
            prepare_split(self.train,test)

    def test_inner_and_outer_diagnostics(self):
        result=diagnostics(self.fold,self.targets)
        self.assertEqual(len(result),36)
        self.assertEqual(set(result.inner_fold),{0,1,2,3})
        self.assertEqual(set(result.target),{'D_SD','D_range','D_adj'})


if __name__ == '__main__':
    unittest.main()
