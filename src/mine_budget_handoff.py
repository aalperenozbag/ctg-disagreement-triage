"""Audit the Stage 7 handoff and run Stage 8 inference only after protocol approval.

Default is an input-only audit; old S1 scores are reported as pending, never
silently corrected. No training, no modification of upstream files.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from .budget_metrics import BUDGETS, top_k_indices
from .mine_budget_inference import (KEYS, FOLD, ROTATIONS, STRATEGIES, METRICS,
                                    evaluate, summarize)
from .split_data import validate_folds
from .stage7_table import reference, random_selection

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/2026-12-16'
DOCTORS = ['doctor1','doctor2','doctor3']
MEMBERS = [f'mean_seed_{i}' for i in range(5)]


def read(path):
    return pd.read_csv(path, float_precision='round_trip')


def require_close(actual, expected, name, atol=1e-9):
    if (not np.isfinite(np.asarray(actual, dtype=float)).all()
            or not np.isfinite(np.asarray(expected, dtype=float)).all()
            or not np.allclose(actual, expected, atol=atol, rtol=0)):
        raise ValueError(f'Mismatch: {name}')


def match(p, expected, reader, name):
    if p.empty or p.columns.duplicated().any() or p.duplicated(KEYS).any():
        raise ValueError(f'Empty or duplicate rows: {name}')
    p = p.sort_values(KEYS).reset_index(drop=True)
    expected = expected.sort_values(KEYS).reset_index(drop=True)
    if not p[KEYS].equals(expected[KEYS]):
        raise ValueError(f'Mismatched test keys: {name}')
    if (not p.scenario.eq('B' if reader else 'A').all()
            or not p.reader.fillna('').eq(reader).all()
            or not p.target.eq(f'D_B_{reader}' if reader else 'D_SD').all()
            or not p.D_high.eq(expected.D_high).all()):
        raise ValueError(f'Wrong rotation, target or label: {name}')
    return p


def audit_rotation(budget, direct, raters, folds, targets, reader, features=None):
    """Validate official scores, labels, random selections and stable ranks.

    Direct ensemble predictions must be available. S1 must match either the
    old center or the intended training median (per fold); mixed updates are
    reported pending. Unknown S1 formulas are rejected, not inferred.
    """
    expected = reference(folds, targets, reader)
    p = match(budget, expected, reader, 'budget')
    d = match(direct, expected, reader, 'direct')
    r = match(raters, expected, reader, 'raters')
    if not d.model.eq('XGBoost').all() or not r.model.eq('Ridge_Raters').all():
        raise ValueError('Wrong model source')
    if not p.S5_source.eq('team').all():
        raise ValueError('S5 must use the official team predictions')
    require_close(p.oracle, expected.sort_values(KEYS).y_true.to_numpy(), 'oracle')
    for raw in (d,r):
        require_close(raw.y_true, p.oracle, 'source target')
    require_close(d.predicted_doctoravg, d[MEMBERS].mean(axis=1), 'ensemble mean')
    require_close(p.S2, d[MEMBERS].var(axis=1,ddof=1), 'S2 sample variance')
    require_close(p.S3, d.S3, 'S3 source')
    if not p.S3.between(0,100).all():
        raise ValueError('Invalid signal-loss percentage')
    if features is not None:
        loss = features.set_index('sequence_id')[['fhr_missing_ratio','ua_missing_ratio']].mean(axis=1,skipna=False)*100
        require_close(p.S3,p.sequence_id.map(loss),'S3 raw quality')
    # S4 was serialized as float32 decimal text, whereas y_pred is float64.
    # Require the exact saved strategy score; allow only its serialization
    # tolerance against the full-precision prediction. Never round for ranking.
    require_close(p.S4, d.S4, 'S4 saved strategy score', atol=0)
    require_close(p.S4, d.y_pred, 'S4 direct prediction', atol=2e-6)
    require_close(p.S4, d.y_score, 'S4 direct ranking', atol=2e-6)
    doctors = [doc for doc in DOCTORS if doc != reader]
    pred = r[['predicted_'+doc for doc in doctors]].to_numpy(float)
    if reader:
        first = p.sequence_id.map(targets.set_index('sequence_id')[reader]).to_numpy(float)
        s5 = np.abs(pred-first[:,None]).mean(axis=1)
    else:
        s5 = pred.std(axis=1,ddof=1)
    require_close(p.S5, s5, 'S5 derived from rater predictions')
    require_close(p.S5, r.S5, 'S5 saved')
    require_close(p.S5, r.y_pred, 'S5 model prediction')
    centers = folds.loc[folds.outer_role.eq('train')].copy()
    centers['doctoravg'] = centers.sequence_id.map(targets.set_index('sequence_id').doctoravg)
    medians = centers.groupby(FOLD).doctoravg.median()
    checks=[]
    for (repeat, fold), g in p.groupby(FOLD,sort=True):
        center = medians.loc[(repeat,fold)]
        predicted = d.loc[g.index,'predicted_doctoravg'].to_numpy()
        new = np.allclose(g.S1,-np.abs(predicted-center),atol=1e-9,rtol=0)
        old = np.allclose(g.S1,-np.abs(predicted-50),atol=1e-9,rtol=0)
        if not new and not old:
            raise ValueError(f'Unrecognized S1 formula in {reader or "A"}, {repeat}/{fold}')
        # The official builder uses canonical test-key ordering and these seeds.
        require_close(g[[f'S0_p{b}' for b in BUDGETS]],
                      random_selection(len(g),[42,repeat,fold]), 'S0 permutations', atol=1e-12)
        for s in STRATEGIES[1:]:
            order = top_k_indices(g[s],g.sequence_id,len(g))
            require_close(g[s+'_rank'].to_numpy()[order],np.arange(1,len(g)+1),f'{s} rank',atol=0)
        checks.append(dict(rotation='B-'+reader if reader else 'A',repeat=int(repeat),
                           outer_fold=int(fold),training_median=float(center),
                           s1_training_median=bool(new),s1_fixed_50=bool(old)))
    return p, checks


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def audit(report_dir, direct_dir, data_dir, folds_path, targets_path, features_path):
    # Match reference()'s existing target/threshold read convention exactly.
    folds = pd.read_csv(folds_path,dtype={'inner_fold':'Int64'})
    targets = pd.read_csv(targets_path)
    if (len(targets)!=3701 or targets.source_record_group.nunique()!=1357
            or targets.sequence_id.duplicated().any() or targets.isna().any().any()):
        raise ValueError('Unexpected shared target dataset')
    validate_folds(folds,targets)
    features = read(features_path)
    if (features.sequence_id.duplicated().any()
            or set(features.sequence_id)!=set(targets.sequence_id)):
        raise ValueError('Unexpected feature coverage')
    scores=targets[DOCTORS].to_numpy(float)
    require_close(targets.doctoravg,scores.mean(axis=1),'doctoravg',atol=1e-8)
    require_close(targets.D_SD,scores.std(axis=1,ddof=1),'D_SD',atol=1e-8)
    for j,doctor in enumerate(DOCTORS):
        require_close(targets['D_B_'+doctor],np.abs(np.delete(scores,j,axis=1)-scores[:,j,None]).mean(axis=1),'D_B',atol=1e-8)
    files=[folds_path,targets_path,features_path]
    blocks, checks={},[]
    for label in ROTATIONS:
        reader='' if label=='A' else label[2:]
        bp=report_dir/label/'budget_inputs.csv.gz'
        dp=direct_dir/label/'predictions.csv.gz'
        rp=(data_dir/'mine-linear-models' if not reader else data_dir/'mine-scenario-b'/label)/'predictions.csv.gz'
        r=read(rp)
        blocks[label], rows=audit_rotation(read(bp),read(dp),r[r.model.eq('Ridge_Raters')],folds,targets,reader,features)
        checks.extend(rows)
        files.extend([bp,dp,rp])
    return blocks,pd.DataFrame(checks),{str(p):digest(p) for p in files}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir',type=Path,default=DEFAULT/'alperen-stage7-report')
    parser.add_argument('--direct-dir',type=Path,default=DEFAULT/'alperen-stage7')
    parser.add_argument('--data-dir',type=Path,default=DEFAULT)
    parser.add_argument('--folds',type=Path,default=ROOT/'results/folds.csv')
    parser.add_argument('--targets',type=Path,default=ROOT/'results/targets.csv')
    parser.add_argument('--features',type=Path,default=ROOT/'data/processed/features.csv')
    parser.add_argument('--check-only',action='store_true',help='Default: validate inputs, no inference')
    parser.add_argument('--run',action='store_true',help='Run official 2,000-draw analysis')
    parser.add_argument('--confirm-final-protocol',action='store_true',help='Explicit team confirmation of final B controls and inference policy')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.run and (args.check_only or not args.confirm_final_protocol or args.output is None):
        parser.error('--run requires --confirm-final-protocol and a fresh --output; no --check-only')
    blocks,checks,hashes=audit(args.report_dir,args.direct_dir,args.data_dir,args.folds,args.targets,args.features)
    print('Structural handoff validation: PASS')
    print(checks.groupby('rotation').s1_training_median.agg(['sum','count']).to_string())
    ready=bool(checks.s1_training_median.all())
    print('S1 training-median status:', 'PASS' if ready else 'PENDING — upstream correction required')
    if not args.run:
        print('Audit only: no formal budget results produced; team protocol confirmation still required.')
        return
    if not ready:
        raise SystemExit('Formal analysis blocked: S1 correction is incomplete.')
    if args.output.exists():
        raise FileExistsError('Choose a fresh output directory')
    fold,points,draws=evaluate(blocks)
    summary,pairs,gains=summarize(points,draws,fold)
    args.output.mkdir(parents=True,exist_ok=False)
    fold.to_csv(args.output/'fold_metrics.csv',index=False)
    summary.to_csv(args.output/'budget_summary.csv',index=False)
    pairs.to_csv(args.output/'paired_comparisons.csv',index=False)
    gains.to_csv(args.output/'relative_to_random.csv',index=False)
    checks.to_csv(args.output/'handoff_validation.csv',index=False)
    np.savez_compressed(args.output/'bootstrap_draws.npz',**draws)
    manifest=dict(complete=True,source_hashes=hashes,n_boot=2000,seed=42,budgets=BUDGETS,
                  strategies=STRATEGIES,metrics=METRICS,rotations=list(draws),
                  python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                  s0_point='1000 official permutations',s0_bootstrap='conditional random expectation; separate ci_reference_estimate',
                  p_method='two-sided null-centered bootstrap with plus-one correction',
                  holm_family='24 contrasts per rotation and metric; A/B-reader-mean recall primary',
                  min_valid_fraction=.95,protocol_confirmed=True)
    (args.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('Budget analysis complete:',args.output)


if __name__=='__main__':
    main()
