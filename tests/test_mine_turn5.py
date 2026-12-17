"""Independent Stage 8 inference tests; no training or final strategy inputs."""
import itertools
import unittest

import numpy as np
import pandas as pd

from src.budget_metrics import BUDGETS, at_k, budget_to_k, top_k_indices
from src.mine_budget_inference import (
    STRATEGIES, METRICS, ROTATIONS, weighted_rank_metrics, random_expected_metrics,
    random_point_metrics, evaluate, summarize, interval, centered_bootstrap_p, holm_adjust,
)
from src.mine_budget_handoff import audit_rotation
from src.stage7_table import random_selection, reference


def fixture():
    # Two repeats, two held-out folds; groups contain multiple segments.
    rows=[]
    for repeat in (1,2):
        for fold in (1,2):
            ids=np.arange(1,13) if (repeat+fold)%2==0 else np.arange(13,25)
            g=pd.DataFrame(dict(repeat=repeat,outer_fold=fold,seed=41+repeat,
                                sequence_id=ids,source_record_group=(ids-1)//2+1,
                                D_high=(ids%3==0).astype(int),oracle=(ids%3).astype(float)))
            # True high records have disagreement 3, not 0.
            g['oracle']=np.where(g.D_high==1,3.,g.oracle)
            for j,s in enumerate(STRATEGIES[1:-1]):
                g[s]=(ids+j)%5
            for j,b in enumerate(BUDGETS):
                g[f'S0_p{b}']=random_selection(len(g),[42,repeat,fold])[:,j]
            rows.append(g)
    a=pd.concat(rows,ignore_index=True)
    blocks={r:a.copy() for r in ROTATIONS}
    # Deliberately different B truth/ranks, same group multiplicities.
    for j,r in enumerate(ROTATIONS[1:],1):
        blocks[r]['D_high']=(a.sequence_id%3==j%3).astype(int)
        blocks[r]['oracle']=np.where(blocks[r].D_high==1,3.+j,1.)
    return blocks


class WeightedBudgetTests(unittest.TestCase):
    def test_weighted_equals_explicit_replication(self):
        rng=np.random.default_rng(20)
        ids=np.array([9,2,7,1,6,3,4,5])
        scores=np.array([5,5,2,5,1,0,2,2])
        truth=np.array([4.,3.,2.,9.,0.,1.,4.,8.])
        high=(truth>=4).astype(int)
        order=top_k_indices(scores,ids,len(ids))
        weights=rng.integers(0,6,size=(30,len(ids)))
        actual=weighted_rank_metrics(weights,high,truth,order)
        for i,w in enumerate(weights):
            # Expand in original ranking order; use copy positions as unique IDs.
            expanded=np.repeat(order,w[order]); n=len(expanded)
            for j,b in enumerate(BUDGETS):
                if n==0:
                    self.assertTrue(np.isnan(actual[i,j]).all()); continue
                m=at_k(high[expanded],np.zeros(n),np.arange(n),budget_to_k(n,b),truth[expanded])
                np.testing.assert_allclose(actual[i,j],[m[x] for x in METRICS],equal_nan=True)
    def test_boundary_copies_are_partial(self):
        m=weighted_rank_metrics(np.array([[7,3]]),np.array([1,0]),np.array([8.,1.]),np.array([0,1]))
        np.testing.assert_allclose(m[0,1],[1/7,1,8])
    def test_empty_and_no_positive_folds(self):
        m=weighted_rank_metrics(np.array([[0,0],[2,1]]),np.array([0,0]),np.array([2.,1.]),np.array([0,1]))
        self.assertTrue(np.isnan(m[0]).all()); self.assertTrue(np.isnan(m[1,:,0]).all())
        np.testing.assert_array_equal(m[1,:,1],0)
    def test_bad_weights_rejected(self):
        for w in (np.array([[1.5,2]]),np.array([[-1,2]])):
            with self.assertRaises(ValueError):
                weighted_rank_metrics(w,np.array([1,0]),np.array([1.,0.]),np.array([0,1]))
    def test_invalid_order_rejected(self):
        with self.assertRaises(ValueError):
            weighted_rank_metrics(np.array([[1,1]]),np.array([1,0]),np.array([1.,0.]),np.array([0,0]))
    def test_random_expectation_matches_exhaustive_subsets(self):
        high=np.array([1,0,1]); truth=np.array([8.,1.,4.]); w=np.array([[2,1,1]])
        actual=random_expected_metrics(w,high,truth)[0]
        h=np.repeat(high,w[0]); y=np.repeat(truth,w[0]); n=len(h)
        for j,b in enumerate(BUDGETS):
            k=budget_to_k(n,b)
            rows=[]
            for subset in itertools.combinations(range(n),k):
                ix=list(subset); hits=h[ix].sum(); rows.append([hits/h.sum(),hits/k,y[ix].mean()])
            np.testing.assert_allclose(actual[j],np.mean(rows,axis=0))
    def test_random_point_uses_official_probabilities(self):
        part=fixture()['A'].iloc[:12]
        result=random_point_metrics(part)
        p=part.S0_p10.to_numpy(); k=budget_to_k(len(part),10)
        np.testing.assert_allclose(result[1],[p@part.D_high/part.D_high.sum(),p@part.D_high/k,p@part.oracle/k])
        bad=part.copy(); bad.iloc[0,bad.columns.get_loc('S0_p10')]=1
        with self.assertRaises(ValueError): random_point_metrics(bad)


class InferenceTests(unittest.TestCase):
    def test_holm_known_values_and_missing(self):
        np.testing.assert_allclose(holm_adjust([.01,.04,.03,.002]),[.03,.06,.06,.008])
        np.testing.assert_allclose(holm_adjust([.01,np.nan,.04]),[.03,np.nan,.08],equal_nan=True)
    def test_centered_p_and_valid_fraction(self):
        self.assertEqual(centered_bootstrap_p(0,np.zeros(100)),1)
        self.assertAlmostEqual(centered_bootstrap_p(1,np.ones(100)),1/101)
        x=np.ones(100); x[:6]=np.nan
        self.assertFalse(interval(1,x)['ci_available']); self.assertTrue(np.isnan(centered_bootstrap_p(1,x)))
    def test_same_draws_and_reader_mean(self):
        blocks=fixture(); _,p,d=evaluate(blocks,n_boot=30,batch_size=7)
        _,p2,d2=evaluate({r:g.sample(frac=1,random_state=8) for r,g in blocks.items()},n_boot=30,batch_size=13)
        for r in p:
            np.testing.assert_allclose(p[r],p2[r]); np.testing.assert_allclose(d[r],d2[r],equal_nan=True)
        np.testing.assert_allclose(d['B-reader-mean'],np.mean([d[r] for r in ROTATIONS[1:]],axis=0),equal_nan=True)
    def test_identical_strategies_have_zero_difference(self):
        blocks=fixture()
        for g in blocks.values(): g['S4']=g.S1
        fold,p,d=evaluate(blocks,n_boot=40); s,pairs,gains=summarize(p,d,fold)
        pair=pairs[(pairs.candidate=='S4')&(pairs.baseline=='S1')]
        np.testing.assert_allclose(pair.difference,0)
        np.testing.assert_allclose(pair.p_raw.dropna(),1)
        self.assertEqual(len(s),5*7*6*3); self.assertEqual(len(pairs),5*4*6*3)
        self.assertEqual(len(gains),5*6*6); self.assertTrue(pairs.holm_family_size.eq(24).all())
    def test_s0_monte_carlo_point_and_ci_reference_are_distinct(self):
        fold,p,d=evaluate(fixture(),n_boot=20)
        s,_,g=summarize(p,d,fold)
        row=s[(s.rotation=="A")&(s.strategy=="S0")&(s.budget_pct==10)&(s.metric=="recall_at_k")].iloc[0]
        self.assertAlmostEqual(row.estimate,p["A"][0,1,0])
        self.assertAlmostEqual(row.ci_reference_estimate,1/12)
        self.assertEqual(row.ci_estimand,"expected_random_review")
        self.assertTrue(g.ci_estimand.eq("ratio_vs_expected_random_review").all())
    def test_missing_rotation_or_rows_rejected(self):
        blocks=fixture(); blocks.pop('B-doctor2')
        with self.assertRaises(ValueError): evaluate(blocks,n_boot=2)
        blocks=fixture(); blocks['B-doctor2']=blocks['B-doctor2'].iloc[1:]
        with self.assertRaises(ValueError): evaluate(blocks,n_boot=2)
    def test_duplicate_rows_rejected(self):
        blocks=fixture(); blocks['A']=pd.concat([blocks['A'],blocks['A'].iloc[:1]])
        with self.assertRaises(ValueError): evaluate(blocks,n_boot=2)
    def test_group_mismatch_rejected(self):
        blocks=fixture(); blocks['B-doctor1'].loc[0,'source_record_group']=999
        with self.assertRaises(ValueError): evaluate(blocks,n_boot=2)
    def test_oracle_point_recall_dominates(self):
        _,p,_=evaluate(fixture(),n_boot=2)
        for a in p.values():
            self.assertTrue((a[-1,:,0]>=a[:-1,:,0]-1e-12).all())
            self.assertTrue((np.diff(a[:,:,0],axis=1)>=-1e-12).all())


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.targets=pd.DataFrame(dict(sequence_id=np.arange(1,9),source_record_group=np.arange(1,9),
                                       doctor1=70.,doctor2=60.,doctor3=80.,doctoravg=70.,D_SD=10.))
        self.folds=self.targets[['sequence_id','source_record_group']].assign(repeat=1,outer_fold=1,seed=42,
                         outer_role=['train']*4+['test']*4)
        expected=reference(self.folds,self.targets,'')
        base=expected.assign(scenario='A',reader='',target='D_SD')
        self.direct=base.assign(model='XGBoost',y_pred=9.,y_score=9.,S3=0.,S4=9.,predicted_doctoravg=71.)
        for j in range(5): self.direct[f'mean_seed_{j}']=71.
        self.raters=base.assign(model='Ridge_Raters',predicted_doctor1=70.,predicted_doctor2=60.,predicted_doctor3=80.,S5=10.,y_pred=10.)
        self.budget=base.assign(S1=-21.,S2=0.,S3=0.,S4=9.,S5=10.,oracle=10.,S5_source='team')
        for j,b in enumerate(BUDGETS): self.budget[f'S0_p{b}']=random_selection(4,[42,1,1])[:,j]
        for s in STRATEGIES[1:]: self.budget[s+'_rank']=np.arange(1,5)
    def audit(self): return audit_rotation(self.budget,self.direct,self.raters,self.folds,self.targets,'')
    def test_old_center_pending_and_corrected_ready(self):
        _,checks=self.audit(); self.assertTrue(checks[0]['s1_fixed_50']); self.assertFalse(checks[0]['s1_training_median'])
        self.budget.S1=-1.; _,checks=self.audit(); self.assertTrue(checks[0]['s1_training_median'])
    def test_wrong_center_rejected(self):
        self.budget.S1=-4.
        with self.assertRaisesRegex(ValueError,'Unrecognized S1'): self.audit()
    def test_rank_or_label_corruption_rejected(self):
        self.budget.loc[0,'S1_rank']=2
        with self.assertRaisesRegex(ValueError,'S1 rank'): self.audit()
        self.budget.loc[0,'S1_rank']=1; self.budget.loc[0,'D_high']=0
        with self.assertRaisesRegex(ValueError,'label'): self.audit()
    def test_wrong_s5_rejected(self):
        self.budget.S5=11.
        with self.assertRaisesRegex(ValueError,'S5'): self.audit()
    def test_wrong_s2_rejected(self):
        self.budget.S2=1.
        with self.assertRaisesRegex(ValueError,'S2'): self.audit()


if __name__=='__main__':
    unittest.main()
