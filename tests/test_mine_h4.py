"""Synthetic regression and leakage tests for the H4 experiment."""
import unittest

import numpy as np
import pandas as pd

from src.mine_h4 import (TARGETS, METRICS, build_partitions, run_experiment,
                         validate_outputs, bootstrap_summary, add_skill)


def fixture():
    rng=np.random.default_rng(42)
    n=36
    ids=pd.Index(np.arange(n),name='sequence_id')
    X=pd.DataFrame({'fhr_signal':rng.normal(size=n),'ua_signal':rng.normal(size=n)},index=ids)
    means=70+2*X.fhr_signal
    spread=8+X.ua_signal
    targets=pd.DataFrame(dict(source_record_group=np.arange(n),doctor1=means,
                             doctor2=means-spread,doctor3=means+spread),index=ids)
    targets['D_SD']=targets[['doctor1','doctor2','doctor3']].std(axis=1,ddof=1)
    targets['D_range']=targets[['doctor1','doctor2','doctor3']].max(axis=1)-targets[['doctor1','doctor2','doctor3']].min(axis=1)
    folds=targets.reset_index()[['sequence_id','source_record_group']].assign(
        repeat=1,outer_fold=1,seed=42,outer_role=['train']*27+['test']*9,
        inner_fold=pd.array([1,2,3]*9+[pd.NA]*9,dtype='Int64'))
    config=dict(feature_columns=list(X.columns),high_quantile=.8,learning_rates=[.1,.2],
                max_depths=[2],max_trees=8,early_stopping_rounds=2,max_bin=32,subsample=.8)
    return folds,targets,X,config


class H4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folds,cls.targets,cls.X,cls.config=fixture()
        cls.only={(1,1)}
        cls.p,cls.f,cls.s,cls.b=run_experiment(cls.folds,cls.targets,cls.X,cls.config,1,cls.only)

    def parts(self,targets):
        tr=self.folds[self.folds.outer_role.eq('train')].set_index('sequence_id')
        te=self.folds[self.folds.outer_role.eq('test')].set_index('sequence_id')
        return build_partitions(tr,te,targets)

    def test_inner_biases_independent_of_outer_test(self):
        inner,a,b,rows=self.parts(self.targets)
        mutated=self.targets.copy()
        mutated.loc[27:,'doctor2']-=4
        mutated=mutated.drop(columns=['D_SD','D_range'])
        inner2,a2,b2,rows2=self.parts(mutated)
        np.testing.assert_allclose(a,a2)
        for (i,x,y),(j,x2,y2) in zip(inner,inner2):
            self.assertEqual(i,j)
            np.testing.assert_allclose(x,x2)
            np.testing.assert_allclose(y,y2)
        for x,y in zip(rows,rows2):
            for k in x:
                if not k.endswith('_eval_mean'):
                    self.assertAlmostEqual(x[k],y[k])
        self.assertFalse(np.allclose(b.D_adj,b2.D_adj))

    def test_inner_biases_fitted_on_inner_train_only(self):
        inner,_,_,rows=self.parts(self.targets)
        for i,tr,va in inner:
            scores=self.targets.loc[tr.index,['doctor1','doctor2','doctor3']]
            bias=scores.sub(scores.mean(axis=1),axis=0).mean()
            row=next(r for r in rows if r['inner_fold']==i)
            np.testing.assert_allclose([row['bias_'+d] for d in bias.index],bias)
            truth=self.targets.loc[va.index,bias.index].sub(bias,axis=1).std(axis=1,ddof=1)
            np.testing.assert_allclose(va.D_adj,truth)

    def test_actual_xgb_grid_and_outputs(self):
        validate_outputs(self.p,self.f,self.s,self.b,self.folds,self.targets,self.config,self.only)
        self.assertEqual(len(self.p),18)
        self.assertEqual(len(self.s),12)
        self.assertEqual(len(self.b),4)
        self.assertEqual(set(self.p.target),set(TARGETS))

    def test_corrupted_truth_or_search_rejected(self):
        p=self.p.copy(); p.loc[0,'y_true']+=1
        with self.assertRaises((ValueError,AssertionError)):
            validate_outputs(p,self.f,self.s,self.b,self.folds,self.targets,self.config,self.only)
        s=self.s.copy(); s.loc[0,'selected']=not s.loc[0,'selected']
        with self.assertRaises((ValueError,AssertionError)):
            validate_outputs(self.p,self.f,s,self.b,self.folds,self.targets,self.config,self.only)

    def test_non_signal_input_rejected(self):
        x=self.X.assign(doctor1=self.targets.doctor1)
        cfg=dict(self.config,feature_columns=list(x.columns))
        with self.assertRaises(ValueError):
            run_experiment(self.folds,self.targets,x,cfg,1,self.only)

    def test_bootstrap_reproducible_and_matched(self):
        a,b,d=bootstrap_summary(self.p,self.f,n_boot=50)
        a2,b2,d2=bootstrap_summary(self.p,self.f,n_boot=50)
        pd.testing.assert_frame_equal(a,a2)
        pd.testing.assert_frame_equal(b,b2)
        for t in TARGETS:
            np.testing.assert_allclose(d[t],d2[t],equal_nan=True)
        self.assertEqual(len(a),18)
        self.assertEqual(len(b),5)
        i=METRICS.index('mean_disagreement')
        np.testing.assert_allclose(d['mean_disagreement_reduction_pct'],100*(1-d['D_adj'][:,i]/d['D_SD'][:,i]),equal_nan=True)
        broken=self.p.copy(); broken.loc[broken.target.eq('D_adj'),'source_record_group']+=100
        with self.assertRaises(ValueError):
            bootstrap_summary(broken,self.f,n_boot=5)

    def test_skill_reference(self):
        a=add_skill(np.array([1.,2.,.5,.6,10.,4.,8.]))
        self.assertAlmostEqual(a[-2],.75)
        self.assertAlmostEqual(a[-1],.75)


if __name__=='__main__':
    unittest.main()
