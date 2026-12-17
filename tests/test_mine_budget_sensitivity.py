import unittest
import numpy as np
import pandas as pd
from test_mine_turn5 import fixture
from src.mine_budget_inference import evaluate, summarize, KEYS
from src.mine_budget_sensitivity import evaluate_a, summarize_a, label_reference, relabel, range_block, verify_anchor

class BudgetSensitivityTests(unittest.TestCase):
    def test_single_scope_matches_official(self):
        blocks=fixture(); f,p,d=evaluate(blocks,n_boot=30,batch_size=7)
        a,x,y=evaluate_a(blocks['A'],n_boot=30,batch_size=11)
        np.testing.assert_allclose(x,p['A']);np.testing.assert_allclose(y,d['A'],equal_nan=True)
        verify_anchor(a,f[f.rotation.eq('A')])
        for l,r in zip(summarize_a(x,y,a),summarize(p,d,f)):
            pd.testing.assert_frame_equal(l.reset_index(drop=True),r[r.rotation.eq('A')].reset_index(drop=True))
    def test_train_only_cutoff(self):
        folds=pd.DataFrame(dict(repeat=[1]*4,outer_fold=[1]*4,sequence_id=[1,2,3,4],source_record_group=[1,2,3,4],seed=[42]*4,outer_role=['train','train','test','test']))
        t=pd.DataFrame(dict(sequence_id=[1,2,3,4],D_SD=[1.,3.,2.,100.]))
        a=label_reference(folds,t,'D_SD',20);t.loc[3,'D_SD']=1000
        b=label_reference(folds,t,'D_SD',20)
        np.testing.assert_allclose(a.cutoff,b.cutoff);self.assertAlmostEqual(a.cutoff.iloc[0],2.6)
    def test_relabel_preserves_rankings(self):
        a=fixture()['A'];ref=a[KEYS+['oracle','D_high']].copy();ref.D_high=1-ref.D_high
        p=relabel(a,ref);pd.testing.assert_frame_equal(p.drop(columns='D_high'),a.sort_values(KEYS).reset_index(drop=True).drop(columns='D_high'))
    def test_range_uses_frozen_raters_and_new_direct(self):
        a=fixture()['A'].sort_values(KEYS).reset_index(drop=True)
        r=a[KEYS].assign(scenario='A',reader='',target='D_SD',model='Ridge_Raters',y_true=a.oracle,predicted_doctor1=10.,predicted_doctor2=8.,predicted_doctor3=15.)
        a['S5']=r[['predicted_doctor1','predicted_doctor2','predicted_doctor3']].std(axis=1,ddof=1)
        ref=a[KEYS].assign(oracle=a.oracle*2,D_high=a.D_high)
        x=a[KEYS].assign(scenario='A',reader='',target='D_range',model='XGBoost',y_true=ref.oracle,y_pred=ref.oracle+.1,y_score=ref.oracle+.1,high_20=ref.D_high)
        p=range_block(a,ref,x,r,20)
        np.testing.assert_allclose(p.S5,7.);np.testing.assert_allclose(p.S4,x.y_score);np.testing.assert_allclose(p.S1,a.S1)
        with self.assertRaises(ValueError):range_block(a,ref,x.iloc[:-1],r,20)
    def test_anchor_rejects_different_metric(self):
        a,_,_=evaluate_a(fixture()['A'],n_boot=2);b=a.copy();b.loc[0,'recall_at_k']+=.1
        with self.assertRaises(AssertionError):verify_anchor(a,b)

if __name__=='__main__': unittest.main()
