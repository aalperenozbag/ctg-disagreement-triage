"""Re-evaluate Scenario A high-disagreement thresholds on frozen regressors.

No model fitting; each cutoff uses only the corresponding outer training fold.
K0/K2 are the published full-grid controls; XGBoost is the frozen H4/S4 model.
AP intervals use matched source-group resampling across repeats and thresholds.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .split_data import ROOT, FOLDS_PATH, validate_folds
from .evaluation_metrics import calculate_pr_auc
from .group_bootstrap import _weighted_ap
from .mine_budget_inference import interval

KEYS = ['repeat','outer_fold','sequence_id','source_record_group','seed']
FOLD = KEYS[:2]
PERCENT = (10,20,30)
MODELS = ('K0','K2','XGBoost')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matches(path, expected):
    data=Path(path).read_bytes(); lf=data.replace(b'\r\n',b'\n')
    return expected in {hashlib.sha256(b).hexdigest() for b in (data,lf,lf.replace(b'\n',b'\r\n'))}


def reference(folds, targets):
    y=targets.set_index('sequence_id').D_SD
    frames=[]
    for _,g in folds.groupby(FOLD,sort=True):
        tr=g[g.outer_role.eq('train')]; te=g[g.outer_role.eq('test')][KEYS].copy()
        if set(tr.source_record_group)&set(te.source_record_group):
            raise ValueError('Source group overlap')
        te['y_true']=te.sequence_id.map(y)
        for pct in PERCENT:
            cutoff=y.loc[tr.sequence_id].quantile(round(1-pct/100,1))
            te[f'cutoff_{pct}']=cutoff
            te[f'high_{pct}']=te.y_true.ge(cutoff).astype(int)
        frames.append(te)
    return pd.concat(frames,ignore_index=True).sort_values(KEYS).reset_index(drop=True)


def align(p, ref, model):
    p=p.sort_values(KEYS).reset_index(drop=True)
    if (not p[KEYS].equals(ref[KEYS]) or not p.scenario.eq('A').all()
        or not p.target.eq('D_SD').all() or not p.model.eq(model).all()
        or not p.reader.fillna('').eq('').all() or not np.isfinite(p[['y_true','y_pred','y_score']]).all().all()
        or not np.array_equal(p.y_pred,p.y_score)):
        raise ValueError(f'Invalid frozen predictions: {model}')
    np.testing.assert_allclose(p.y_true,ref.y_true,atol=1e-10,rtol=0)
    np.testing.assert_array_equal(p.D_high,ref.high_20)
    return ref.assign(model=model,y_score=p.y_score)


def evaluate(blocks, n_boot=2000, seed=42):
    if set(blocks)!=set(MODELS) or n_boot<2: raise ValueError('Expected all three models and at least two draws')
    ref=blocks['K0']; groups=pd.Index(sorted(ref.source_record_group.unique())); n=len(groups)
    if n<2: raise ValueError('Insufficient source groups')
    rng=np.random.default_rng(seed)
    counts=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(n_boot)],dtype=np.int32)
    foldrows=[]; rows=[]; draws={}
    for model in MODELS:
        p=blocks[model].reset_index(drop=True)
        if not p[KEYS].equals(ref[KEYS]): raise ValueError('Mismatched model keys')
        codes=groups.get_indexer(p.source_record_group)
        for pct in PERCENT:
            boot=np.zeros(n_boot); points=[]
            for (r,f),g in p.groupby(FOLD,sort=True):
                high=g[f'high_{pct}'].to_numpy();score=g.y_score.to_numpy()
                ap=calculate_pr_auc(high,score);points.append(ap)
                foldrows.append(dict(target='D_SD',model=model,repeat=r,outer_fold=f,upper_pct=pct,cutoff=g[f'cutoff_{pct}'].iloc[0],test_size=len(g),positives=int(high.sum()),pr_auc_ap=ap))
                for i in range(0,n_boot,128):
                    w=counts[i:i+128,codes[g.index]]
                    boot[i:i+len(w)]+=_weighted_ap(w,high,score)
            boot/=len(points);point=float(np.mean(points));draws[f'{model}_{pct}']=boot
            rows.append(dict(target='D_SD',model=model,upper_pct=pct,metric='pr_auc_ap',estimate=point,**interval(point,boot)))
    summary=pd.DataFrame(rows);comp=[]
    for pct in PERCENT:
        q=summary[summary.upper_pct.eq(pct)].set_index('model').estimate
        delta=q.XGBoost-q.K2; b=draws[f'XGBoost_{pct}']-draws[f'K2_{pct}']
        comp.append(dict(target='D_SD',upper_pct=pct,metric='pr_auc_ap',contrast='XGBoost minus K2',estimate=delta,**interval(delta,b)))
    return pd.DataFrame(foldrows),summary,pd.DataFrame(comp),draws


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds',type=Path,default=FOLDS_PATH);parser.add_argument('--targets',type=Path,default=ROOT/'results/targets.csv')
    parser.add_argument('--baseline-dir',type=Path,default=ROOT/'results/stage-6-full-grid')
    parser.add_argument('--h4-dir',type=Path,default=ROOT/'results/2026-12-17/mine-h4-local')
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.output.exists():parser.error('Choose a fresh output directory')
    base=args.baseline_dir;h4=args.h4_dir
    m=json.loads((base/'run.json').read_text());h=json.loads((h4/'run.json').read_text())
    if not m.get('full_grid') or not h.get('complete') or h.get('pilot'):raise ValueError('Full frozen runs required')
    for name,path in [('folds',args.folds),('targets',args.targets)]:
        if not all(matches(path,x) for x in (m['hashes'][name],h['input_hashes'][name])):raise ValueError(f'{name} checksum mismatch')
    for name,expected in h['files'].items():
        if digest(h4/name)!=expected:raise ValueError(f'H4 checksum mismatch: {name}')
    folds=pd.read_csv(args.folds);targets=pd.read_csv(args.targets);validate_folds(folds,targets)
    ref=reference(folds,targets)
    b=pd.read_csv(base/'predictions.csv.gz',float_precision='round_trip');x=pd.read_csv(h4/'predictions.csv.gz',float_precision='round_trip')
    blocks={name:align(b[b.model.eq(name)],ref,name) for name in ('K0','K2')}
    blocks['XGBoost']=align(x[x.target.eq('D_SD')],ref,'XGBoost')
    f,s,c,d=evaluate(blocks)
    if len(ref)!=11103 or len(f)!=135 or len(s)!=9 or len(c)!=3:raise ValueError('Unexpected full-run dimensions')
    args.output.mkdir(parents=True,exist_ok=False)
    for name,frame in [('fold_metrics',f),('model_summary',s),('paired_comparison',c)]:frame.to_csv(args.output/(name+'.csv'),index=False)
    np.savez_compressed(args.output/'bootstrap_draws.npz',**d)
    manifest=dict(complete=True,scenario='A',target='D_SD',upper_pct=PERCENT,bootstrap_draws=2000,bootstrap_seed=42,model_training=False,models=MODELS,source_note='K0/K2 published full-grid; XGBoost frozen H4 D_SD; original model training thread counts retained',source_sha256={k:digest(p) for k,p in [('folds',args.folds),('targets',args.targets),('baseline_predictions',base/'predictions.csv.gz'),('baseline_manifest',base/'run.json'),('h4_predictions',h4/'predictions.csv.gz'),('h4_manifest',h4/'run.json')]},implementation_sha256=digest(__file__),files={p.name:digest(p) for p in args.output.iterdir()})
    (args.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(s.to_string(index=False));print(c.to_string(index=False));print('D_SD threshold sensitivity complete',args.output)

if __name__=='__main__':main()
