"""Sensitivity of fixed review rankings; no fitting or upstream modifications.

A: D_SD (10/30%, original 20% anchor), D_range (10/20/30%).
B: D_B per reader (10/30%, original 20% anchor), never redefine B as range.
Same source-group resampling, top-k and Holm policy as primary budget experiment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .budget_metrics import BUDGETS, budget_to_k, top_k_indices
from .mine_budget_handoff import audit, digest, read, require_close
from .mine_budget_inference import (KEYS, FOLD, ROTATIONS, STRATEGIES, METRICS,
    evaluate, summarize, weighted_rank_metrics, random_expected_metrics,
    random_point_metrics, interval, centered_bootstrap_p, holm_adjust, divide)
from .mine_threshold_sensitivity import matches
from .split_data import ROOT

DOCTORS = ('doctor1', 'doctor2', 'doctor3')
PERCENT = (10, 20, 30)
DAY = ROOT / 'results/2026-12-17'
PRIOR = ROOT / 'results/2026-12-16'


def label_reference(folds, targets, target, pct):
    if pct not in PERCENT:
        raise ValueError('Unsupported threshold')
    y = targets.set_index('sequence_id')[target]
    tr = folds[folds.outer_role.eq('train')].copy()
    tr['truth'] = tr.sequence_id.map(y)
    cut = tr.groupby(FOLD).truth.quantile(round(1-pct/100, 1))
    te = folds.loc[folds.outer_role.eq('test'), KEYS].copy().join(cut.rename('cutoff'), on=FOLD)
    te['oracle'] = te.sequence_id.map(y)
    if not np.isfinite(te[['oracle','cutoff']]).all().all():
        raise ValueError('Missing target or threshold')
    te['D_high'] = te.oracle.ge(te.cutoff).astype(int)
    return te.sort_values(KEYS).reset_index(drop=True)


def aligned(p, ref):
    p = p.sort_values(KEYS).reset_index(drop=True)
    if p.duplicated(KEYS).any() or not p[KEYS].equals(ref[KEYS]):
        raise ValueError('Mismatched held-out keys')
    return p


def relabel(block, ref):
    p = aligned(block, ref).copy()
    require_close(p.oracle, ref.oracle, 'unchanged target')
    p['D_high'] = ref.D_high
    return p


def range_block(block, ref, direct, raters, pct):
    p = aligned(block, ref).copy()
    x, r = aligned(direct, ref), aligned(raters, ref)
    for frame, target, model in [(x,'D_range','XGBoost'),(r,'D_SD','Ridge_Raters')]:
        if not (frame.scenario.eq('A').all() and frame.reader.fillna('').eq('').all()
                and frame.target.eq(target).all() and frame.model.eq(model).all()):
            raise ValueError('Wrong frozen model or scenario')
    require_close(x.y_true, ref.oracle, 'range truth', atol=1e-10)
    np.testing.assert_array_equal(x[f'high_{pct}'], ref.D_high)
    require_close(x.y_pred, x.y_score, 'range direct ranking', atol=0)
    require_close(r.y_true, p.oracle, 'original rater truth')
    scores = r[['predicted_'+d for d in DOCTORS]].to_numpy(float)
    require_close(scores.std(axis=1,ddof=1), p.S5, 'original S5')
    p['S4'] = x.y_score
    p['S5'] = np.ptp(scores, axis=1)
    p['oracle'], p['D_high'] = ref.oracle, ref.D_high
    p['target'] = 'D_range'
    # Never keep obsolete ranks alongside modified scores.
    for strategy in ('S4','S5','oracle'):
        for _,g in p.groupby(FOLD):
            order = top_k_indices(g[strategy],g.sequence_id,len(g))
            p.loc[g.index[order],strategy+'_rank'] = np.arange(1,len(g)+1)
    return p


def evaluate_a(part, n_boot=2000, seed=42, batch_size=64):
    """Single actual A scope; same estimator as original multi-rotation run."""
    part = part.sort_values(KEYS).reset_index(drop=True)
    if part.duplicated(KEYS).any() or n_boot<2 or batch_size<1:
        raise ValueError('Invalid A analysis')
    codes,groups = pd.factorize(part.source_record_group,sort=True)
    n=len(groups)
    if n<2: raise ValueError('Insufficient source groups')
    rng=np.random.default_rng(seed)
    counts=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(n_boot)],dtype=np.int32)
    shape=(len(STRATEGIES),len(BUDGETS),len(METRICS))
    point=np.zeros(shape); sample=np.zeros((n_boot,*shape)); rows=[]
    folds=list(part.groupby(FOLD,sort=True))
    for (repeat,fold),g in folds:
        high,truth=g.D_high.to_numpy(int),g.oracle.to_numpy(float)
        one=np.ones((1,len(g)),dtype=np.int32)
        expected=random_expected_metrics(one,high,truth)[0]
        orders=[top_k_indices(g[s],g.sequence_id,len(g)) for s in STRATEGIES[1:]]
        local=np.array([random_point_metrics(g)]+[weighted_rank_metrics(one,high,truth,o)[0] for o in orders])
        point+=local
        for j,s in enumerate(STRATEGIES):
            for b,pct in enumerate(BUDGETS):
                rows.append(dict(rotation='A',repeat=repeat,outer_fold=fold,strategy=s,budget_pct=pct,
                    test_size=len(g),k=budget_to_k(len(g),pct),positives=int(high.sum()),
                    **dict(zip(METRICS,local[j,b])),
                    **{f'random_expected_{m}':expected[b,i] if s=='S0' else np.nan for i,m in enumerate(METRICS)}))
        for i in range(0,n_boot,batch_size):
            w=counts[i:i+batch_size,codes[g.index]]
            sample[i:i+len(w),0]+=random_expected_metrics(w,high,truth)
            for j,o in enumerate(orders,1):
                sample[i:i+len(w),j]+=weighted_rank_metrics(w,high,truth,o)
    return pd.DataFrame(rows), point/len(folds), sample/len(folds)


def summarize_a(p,d,f):
    """Identical A estimands and Holm family to primary analysis."""
    summary=[]; pairs=[]; gains=[]
    expected=f[f.strategy.eq('S0')].groupby('budget_pct')[[f'random_expected_{m}' for m in METRICS]].agg(lambda s:s.mean(skipna=False)).loc[list(BUDGETS)].to_numpy()
    for b,budget in enumerate(BUDGETS):
        for m,metric in enumerate(METRICS):
            for j,strategy in enumerate(STRATEGIES):
                value=p[j,b,m]; ci=expected[b,m] if j==0 else value
                summary.append(dict(rotation='A',budget_pct=budget,metric=metric,strategy=strategy,estimate=value,
                    ci_reference_estimate=ci,ci_estimand='expected_random_review' if j==0 else 'strategy_metric',**interval(ci,d[:,j,b,m])))
            for candidate in ('S4','S5'):
                for baseline in ('S1','S2'):
                    c,a=STRATEGIES.index(candidate),STRATEGIES.index(baseline)
                    delta=p[c,b,m]-p[a,b,m]; draw=d[:,c,b,m]-d[:,a,b,m]
                    pairs.append(dict(rotation='A',budget_pct=budget,metric=metric,candidate=candidate,baseline=baseline,
                        difference=delta,**interval(delta,draw),p_raw=centered_bootstrap_p(delta,draw),primary=metric=='recall_at_k'))
        for j,strategy in enumerate(STRATEGIES[1:],1):
            ratio=float(divide(p[j,b,0],p[0,b,0])); ci=float(divide(p[j,b,0],expected[b,0]))
            gains.append(dict(rotation='A',budget_pct=budget,strategy=strategy,recall_ratio=ratio,relative_increase_pct=100*(ratio-1),
                ratio_vs_expected_random=ci,ci_estimand='ratio_vs_expected_random_review',**interval(ci,divide(d[:,j,b,0],d[:,0,b,0]))))
    pairs=pd.DataFrame(pairs)
    pairs['p_holm']=pairs.groupby(['rotation','metric'],sort=False).p_raw.transform(holm_adjust)
    pairs['reject_holm_0_05']=pairs.p_holm.le(.05).where(pairs.p_holm.notna(),pd.NA).astype('boolean')
    pairs['holm_family_size']=pairs.groupby(['rotation','metric']).p_raw.transform('size')
    return pd.DataFrame(summary),pairs,pd.DataFrame(gains)


def verify_anchor(actual, saved):
    keys=['rotation',*FOLD,'strategy','budget_pct']
    a=actual.sort_values(keys).reset_index(drop=True); b=saved.sort_values(keys).reset_index(drop=True)
    if not a[keys].equals(b[keys]): raise ValueError('Primary budget fold keys differ')
    for col in set(a.columns)-set(keys):
        np.testing.assert_allclose(a[col],b[col],atol=1e-10,rtol=0,equal_nan=True,err_msg=col)


def verify_sources(primary, hashes):
    if not primary.get('complete') or not primary.get('protocol_confirmed') or primary.get('n_boot')!=2000 or primary.get('seed')!=42:
        raise ValueError('Official primary run required')
    old={k.replace('\\','/'):v for k,v in primary['source_hashes'].items()}
    for path,actual in hashes.items():
        path=Path(path); suffix=path.resolve().relative_to(ROOT.resolve()).as_posix()
        expected=[v for k,v in old.items() if k.endswith('/'+suffix)]
        if len(expected)!=1 or (actual!=expected[0] and (path.suffix not in ('.csv','.json') or not matches(path,expected[0]))):
            raise ValueError(f'Primary input checksum mismatch: {suffix}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--range-dir',type=Path,default=DAY/'mine-range-local')
    parser.add_argument('--primary-dir',type=Path,default=DAY/'mine-budget-analysis')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if args.output.exists(): parser.error('Choose a fresh output directory')
    folds_path=ROOT/'results/folds.csv'; targets_path=ROOT/'results/targets.csv'
    blocks,checks,hashes=audit(PRIOR/'alperen-stage7-report',PRIOR/'alperen-stage7',PRIOR,folds_path,targets_path,ROOT/'data/processed/features.csv')
    if not checks.s1_training_median.all(): raise ValueError('S1 correction required')
    primary=json.loads((args.primary_dir/'run.json').read_text()); verify_sources(primary,hashes)
    folds=pd.read_csv(folds_path); targets=pd.read_csv(targets_path)
    rm=json.loads((args.range_dir/'run.json').read_text())
    if not rm.get('complete') or rm.get('pilot') or rm.get('target')!='D_range' or rm.get('n_outer_folds')!=15 or rm.get('n_predictions')!=33309:
        raise ValueError('Completed range run required')
    for name,path in [('folds',folds_path),('targets',targets_path)]:
        if not matches(path,rm['input_hashes'][name]): raise ValueError(f'Range input mismatch: {name}')
    for name,expected in rm['files'].items():
        if digest(args.range_dir/name)!=expected: raise ValueError(f'Range output checksum mismatch: {name}')
    direct=read(args.range_dir/'predictions.csv.gz');direct=direct[direct.model.eq('XGBoost')]
    raters=read(PRIOR/'mine-linear-models/predictions.csv.gz');raters=raters[raters.model.eq('Ridge_Raters')]
    original_f,_,_=evaluate(blocks,n_boot=2)
    verify_anchor(original_f,read(args.primary_dir/'fold_metrics.csv'))
    cases={}
    for pct in (10,30):
        cases['original',pct]={}
        for rot,p in blocks.items():
            target='D_SD' if rot=='A' else 'D_B_'+rot[2:]
            ref=label_reference(folds,targets,target,pct)
            cases['original',pct][rot]=relabel(p,ref)
    for pct in PERCENT:
        cases['D_range',pct]={'A':range_block(blocks['A'],label_reference(folds,targets,'D_range',pct),direct,raters,pct)}
    print('Official source and primary budget anchor validation: PASS',flush=True)
    if args.check_only: return
    records={name:[] for name in ('fold_metrics','budget_summary','paired_comparisons','relative_to_random')}; boot={}
    for (definition,pct),case in cases.items():
        if definition=='original':
            f,p,d=evaluate(case); s,c,g=summarize(p,d,f)
        else:
            f,p,d=evaluate_a(case['A']); s,c,g=summarize_a(p,d,f); d={'A':d}
        for name,frame in zip(records,(f,s,c,g)):
            frame=frame.copy()
            frame.insert(0,'upper_pct',pct);frame.insert(0,'definition',definition)
            frame.insert(2,'target',frame.rotation.map(lambda r:'D_range' if definition=='D_range' else 'D_SD' if r=='A' else 'D_B_reader_mean' if r=='B-reader-mean' else 'D_B_'+r[2:]))
            records[name].append(frame)
        boot.update({f'{definition}_{pct}_{rot}':draw for rot,draw in d.items()})
        print(f'Completed {definition} upper {pct}% ({len(case)} actual rotations)',flush=True)
    outputs={k:pd.concat(v,ignore_index=True) for k,v in records.items()}
    # 2 original threshold analyses x 4 rotations + 3 range analyses x A;
    # summaries additionally include the B-reader macro mean.
    expected={'fold_metrics':11*15*7*6,'budget_summary':13*7*6*3,'paired_comparisons':13*4*6*3,'relative_to_random':13*6*6}
    for name,count in expected.items():
        if len(outputs[name])!=count: raise ValueError(f'Unexpected {name} dimensions')
    args.output.mkdir(parents=True,exist_ok=False)
    for name,frame in outputs.items(): frame.to_csv(args.output/(name+'.csv'),index=False,lineterminator='\n')
    np.savez_compressed(args.output/'bootstrap_draws.npz',**boot)
    manifest=dict(complete=True,model_training=False,bootstrap_draws=2000,seed=42,
        cases=['original_10','original_30','D_range_10','D_range_20','D_range_30'],
        original_20='unchanged primary analysis; all fold metrics verified',
        range_scope='A only; S4 direct range XGBoost, S5 range of frozen Ridge_Raters predictions',
        original_scope='A and B reader rotations; original rankings unchanged',
        holm_family='24 contrasts per definition/threshold/rotation/metric; sensitivity exploratory, not jointly adjusted across definitions',
        source_sha256={Path(k).resolve().relative_to(ROOT.resolve()).as_posix():v for k,v in hashes.items()},
        primary_manifest_sha256=digest(args.primary_dir/'run.json'),primary_fold_sha256=digest(args.primary_dir/'fold_metrics.csv'),
        range_manifest_sha256=digest(args.range_dir/'run.json'),implementation_sha256=digest(Path(__file__)),
        output_rows=expected,files={p.name:digest(p) for p in args.output.iterdir()})
    (args.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    s=outputs['budget_summary'];print(s[s.metric.eq('recall_at_k') & s.budget_pct.eq(10) & s.strategy.isin(['S0','S1','S2','S4','S5','oracle'])][['definition','upper_pct','rotation','strategy','estimate','ci_low','ci_high']].to_string(index=False))
    print('Budget sensitivity complete',args.output)

if __name__=='__main__': main()
