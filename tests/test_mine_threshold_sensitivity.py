import unittest
import numpy as np
import pandas as pd
from src.mine_threshold_sensitivity import reference, align, evaluate, MODELS


class TestThresholdSensitivity(unittest.TestCase):
    def setUp(self):
        self.targets=pd.DataFrame({'sequence_id':range(1,9),'D_SD':[1.,2.,3.,4.,0.,1.,4.,5.]})
        self.folds=pd.DataFrame({'sequence_id':range(1,9),'source_record_group':range(1,9),'repeat':1,'outer_fold':1,'seed':42,'outer_role':['train']*4+['test']*4})
        self.ref=reference(self.folds,self.targets)

    def test_cutoffs_train_only(self):
        changed=self.targets.copy();changed.loc[changed.sequence_id>4,'D_SD']+=100
        other=reference(self.folds,changed)
        for pct in (10,20,30):
            np.testing.assert_array_equal(self.ref[f'cutoff_{pct}'],other[f'cutoff_{pct}'])
            self.assertEqual(other[f'high_{pct}'].sum(),4)

    def test_group_overlap_rejected(self):
        broken=self.folds.copy();broken.loc[broken.sequence_id==5,'source_record_group']=1
        with self.assertRaises(ValueError):reference(broken,self.targets)

    def test_alignment_rejects_label_changes(self):
        p=self.ref.assign(scenario='A',reader='',model='XGBoost',target='D_SD',D_high=self.ref.high_20,y_pred=self.ref.y_true,y_score=self.ref.y_true)
        align(p,self.ref,'XGBoost');p.loc[0,'D_high']=1-p.loc[0,'D_high']
        with self.assertRaises(AssertionError):align(p,self.ref,'XGBoost')

    def test_perfect_ranking_and_paired_draws(self):
        blocks={m:self.ref.assign(model=m,y_score=self.ref.y_true if m=='XGBoost' else 1.) for m in MODELS}
        f,s,c,d=evaluate(blocks,n_boot=100,seed=42)
        np.testing.assert_allclose(s[s.model=='XGBoost'].estimate,1.)
        self.assertTrue((c.estimate>0).all());self.assertEqual(len(f),9)
        np.testing.assert_array_equal(d['K0_20'],d['K2_20'])

if __name__=='__main__': unittest.main()
