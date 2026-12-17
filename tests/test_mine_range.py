import unittest
import numpy as np
import pandas as pd
from test_mine_h4 import fixture
from src.mine_range import run_experiment, validate_outputs, range_parts, summarize

class RangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds,cls.targets,cls.X,cls.config=fixture()
        cls.targets['doctoravg']=cls.targets[['doctor1','doctor2','doctor3']].mean(axis=1)
        cls.config.update(pilot={'learning_rate':.1,'max_depth':2},k2_trees=5)
        cls.p,cls.f,cls.s,cls.a=run_experiment(cls.folds,cls.targets,cls.X,cls.config,1,{(1,1)})

    def validate(self,p=None,f=None,s=None,a=None):
        validate_outputs(self.p if p is None else p,self.f if f is None else f,self.s if s is None else s,self.a if a is None else a,self.folds,self.targets,self.config,{(1,1)})

    def test_real_training(self):
        self.validate();self.assertEqual(len(self.p),27);self.assertEqual(len(self.f),9);self.assertEqual(len(self.s),6);self.assertEqual(len(self.a),27)

    def test_target_and_thresholds(self):
        tr=self.folds[self.folds.outer_role.eq('train')].set_index('sequence_id');te=self.folds[self.folds.outer_role.eq('test')].set_index('sequence_id')
        inner,a,b,cuts=range_parts(tr,te,self.targets)
        np.testing.assert_allclose(b.D_range,self.targets.loc[te.index,'D_range'])
        for q in (.7,.8,.9):self.assertAlmostEqual(cuts[q],a.D_range.quantile(q))
        changed=self.targets.copy();changed.loc[te.index,'doctor2']-=3;changed=changed.drop(columns=['D_SD','D_range'])
        inner2,a2,b2,cuts2=range_parts(tr,te,changed)
        np.testing.assert_allclose(a,a2);np.testing.assert_allclose(list(cuts.values()),list(cuts2.values()))
        for x,y in zip(inner,inner2):np.testing.assert_allclose(x[1],y[1]);np.testing.assert_allclose(x[2],y[2])
        self.assertFalse(np.allclose(b.D_range,b2.D_range))

    def test_outer_test_scores_do_not_change_fitted_predictions(self):
        changed=self.targets.copy()
        ids=self.folds.loc[self.folds.outer_role.eq('test'),'sequence_id']
        changed.loc[ids,'doctor2']-=3
        scores=changed[['doctor1','doctor2','doctor3']]
        changed['doctoravg']=scores.mean(axis=1)
        changed['D_SD']=scores.std(axis=1,ddof=1)
        changed['D_range']=scores.max(axis=1)-scores.min(axis=1)
        p,f,s,a=run_experiment(self.folds,changed,self.X,self.config,1,{(1,1)})
        np.testing.assert_allclose(p.y_pred,self.p.y_pred,atol=0,rtol=0)
        pd.testing.assert_frame_equal(s,self.s)
        pd.testing.assert_frame_equal(a,self.a)
        self.assertFalse(np.allclose(p.y_true,self.p.y_true))

    def test_invalid_truth_or_label(self):
        for name in ('y_true','high_10'):
            p=self.p.copy();p.loc[0,name]+=1
            with self.assertRaises((ValueError,AssertionError)):self.validate(p=p)

    def test_invalid_selection_or_oof(self):
        s=self.s.copy();s.loc[0,'selected']=not s.loc[0,'selected']
        with self.assertRaises((ValueError,AssertionError)):self.validate(s=s)
        a=self.a.copy();a.loc[0,'inner_fold']=99
        with self.assertRaises((ValueError,AssertionError)):self.validate(a=a)

    def test_non_signal_rejected(self):
        X=self.X.assign(doctor1=self.targets.doctor1);config=dict(self.config,feature_columns=list(X.columns))
        with self.assertRaises(ValueError):run_experiment(self.folds,self.targets,X,config,1)

    def test_bootstrap_reproducible(self):
        a,b,d=summarize(self.p,self.f,50);a2,b2,d2=summarize(self.p,self.f,50)
        pd.testing.assert_frame_equal(a,a2);pd.testing.assert_frame_equal(b,b2)
        self.assertEqual(len(a),36);self.assertEqual(len(b),12)
        for k in d:np.testing.assert_allclose(d[k],d2[k],equal_nan=True)
        self.assertTrue(a[(a.model=='K0')&(a.metric=='spearman')].estimate.isna().all())

if __name__=='__main__':unittest.main()
