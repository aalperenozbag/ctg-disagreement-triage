"""Tests for deterministic review-budget metrics and Turn 3 output checks."""
import unittest
import numpy as np
import pandas as pd
from src.budget_metrics import (budget_to_k, top_k_indices, at_k, recall_at_k,
                                precision_at_k, budget_curve)
from src.mine_model_evaluation import group_intervals, validate_outputs
from src.mine_linear_models import run_outer_fold
from test_mine_turn2 import fixture


class BudgetTests(unittest.TestCase):
    def test_known_metrics(self):
        y, scores, ids = [1,0,1,0], [.9,.8,.7,.1], [1,2,3,4]
        self.assertEqual(recall_at_k(y,scores,ids,2), .5)
        self.assertEqual(precision_at_k(y,scores,ids,2), .5)
        self.assertEqual(at_k(y,scores,ids,2,[18,8,16,4])['mean_selected_disagreement'],13)

    def test_rounding(self):
        self.assertEqual(budget_to_k(955,10),95)
        self.assertEqual(budget_to_k(3,5),1)
        self.assertEqual(budget_to_k(10,100),10)

    def test_ties_ignore_labels_and_row_order(self):
        self.assertEqual(top_k_indices([1,1,1],[30,10,20],2).tolist(),[1,2])
        self.assertEqual(top_k_indices([1,1,1],[20,30,10],2).tolist(),[2,0])

    def test_no_positive(self):
        result=at_k([0,0],[2,1],[1,2],1)
        self.assertTrue(np.isnan(result['recall_at_k']))
        self.assertEqual(result['precision_at_k'],0)

    def test_all_positive(self):
        self.assertEqual(recall_at_k([1,1],[2,1],[1,2],1),.5)
        self.assertEqual(precision_at_k([1,1],[2,1],[1,2],1),1)

    def test_invalid_inputs(self):
        for y,s,ids,k in [([1,2],[1,2],[1,2],1),([1,0],[1,np.nan],[1,2],1),
                          ([1,0],[1,2],[1,1],1),([1,0],[1,2],[1,2],0),
                          ([1,0],[1,2],[1],1),([1,0],[1,2],[1,2],3)]:
            with self.subTest(y=y,s=s,ids=ids,k=k),self.assertRaises(ValueError):
                at_k(y,s,ids,k)
        for n,b in [(0,5),(3,0),(3,101),(3,5.5)]:
            with self.assertRaises(ValueError): budget_to_k(n,b)

    def test_curve_nested(self):
        curve=budget_curve([1,0]*20,np.arange(40),np.arange(40))
        self.assertEqual(curve.k.tolist(),[2,4,6,8,12,20])
        self.assertTrue(curve.recall_at_k.is_monotonic_increasing)


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fold,cls.targets,x=fixture()
        cls.p,cls.m,cls.s=run_outer_fold(cls.fold,cls.targets,x)

    def test_valid_outputs(self):
        self.assertEqual(len(validate_outputs(self.p,self.m,self.s,self.fold,self.targets)),3)

    def test_corrupt_outputs_rejected(self):
        for name in ('D_high','y_true','seed','source_record_group'):
            bad=self.p.copy(); bad.loc[0,name]+=1
            with self.subTest(name=name),self.assertRaises(ValueError):
                validate_outputs(bad,self.m,self.s,self.fold,self.targets)
        with self.assertRaises(ValueError):
            validate_outputs(self.p.iloc[1:],self.m,self.s,self.fold,self.targets)

    def test_probability_and_s5_mismatch_rejected(self):
        for model,column in [('Logistic','probability'),('Ridge_Raters','S5')]:
            bad=self.p.copy(); bad.loc[bad.model.eq(model),column]+=1
            with self.assertRaises(ValueError):
                validate_outputs(bad,self.m,self.s,self.fold,self.targets)

    def test_incomplete_grid_rejected(self):
        with self.assertRaises(ValueError):
            validate_outputs(self.p,self.m,self.s.iloc[1:],self.fold,self.targets)

    def test_group_bootstrap_reproducible(self):
        p=self.p[self.p.model.eq('Ridge')]
        a=group_intervals(p,n_boot=20,seed=7)
        b=group_intervals(p.sample(frac=1,random_state=2),n_boot=20,seed=7)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(set(a.metric),{'mae','rmse','spearman','pr_auc_ap'})
        self.assertTrue(a.n_valid.between(0,20).all())

    def test_bootstrap_matches_explicit_group_replication(self):
        from src.evaluation_metrics import score_predictions
        # Both classes in every group; same group counts travel across repeats.
        group_ids=np.repeat(np.arange(4),2)
        truth=np.array([1,4,2,5,3,6,2,7],dtype=float)
        high=np.tile([0,1],4)
        frame=pd.concat([pd.DataFrame(dict(sequence_id=np.arange(8),
            source_record_group=group_ids, scenario='A',reader='',target='D_SD',
            repeat=r,outer_fold=1,model='Ridge',y_true=truth,D_high=high,
            y_pred=truth+np.arange(8)*.1*r,y_score=truth+np.arange(8)*.1*r))
            for r in (1,2)],ignore_index=True)
        result=group_intervals(frame,n_boot=16,seed=42).set_index('metric')
        rng=np.random.default_rng(42)
        rows=[]
        for _ in range(16):
            picked=rng.integers(4,size=4)
            replica=pd.concat([frame[frame.source_record_group.eq(g)] for g in picked])
            rows.append(pd.DataFrame([score_predictions(g.y_true,g.D_high,g.y_pred)
                                       for _,g in replica.groupby('repeat')]).mean())
        reference=pd.DataFrame(rows).quantile([.025,.975])
        for metric in result.index:
            np.testing.assert_allclose(result.loc[metric,['ci_low','ci_high']].astype(float),reference[metric])


if __name__=='__main__':
    unittest.main()
