"""Scenario A sensitivity: range target, direct XGB vs mean-score control.

Reuse the H4 nested trainer and the original K2 recipe. No outer-test scores
enter model fitting; alternate upper-percent labels never select regressors.
"""
import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

from .evaluation_metrics import score_predictions
from .feasibility import make_xgb
from .mine_feasibility import add_input_arguments, load_shared_inputs, sha256, verify_input_hashes, versions
from .mine_h4 import fit_target
from .mine_sensitivity import prepare_split
from .mine_budget_inference import interval
from .stage7_table import resampled_metrics
from .split_data import ROOT, KEYS

TARGET = 'D_range'
MODELS = ('K0', 'K2', 'XGBoost')
PERCENT = (10, 20, 30)
FOLD = ['repeat', 'outer_fold']
MATCH = [*FOLD, *KEYS, 'seed']
METRICS = ('mae', 'rmse', 'spearman', 'pr_auc_ap')


def range_parts(train, test, targets):
    inner = []
    for i in (1, 2, 3):
        mask = train.inner_fold.eq(i)
        a,b,_,_ = prepare_split(targets.loc[train.index[~mask]], targets.loc[train.index[mask]])
        inner.append((i,a,b))
    a,b,_,cuts = prepare_split(targets.loc[train.index], targets.loc[test.index])
    return inner,a,b,cuts[TARGET]


def k2_range(X, train, test, targets, config, seed, threads):
    """Original K2: train-only OOF mean predictions -> quadratic range mapping."""
    params, trees = config['pilot'], config['k2_trees']
    means = targets.loc[train.index, 'doctoravg']
    oof = pd.Series(np.nan, index=train.index, dtype=float)
    for i in (1,2,3):
        valid = train.inner_fold.eq(i)
        reg = make_xgb(params, config, seed, trees, threads)
        reg.fit(X.loc[train.index[~valid]], means.loc[~valid])
        oof.loc[valid] = reg.predict(X.loc[train.index[valid]])
    if not np.isfinite(oof).all():
        raise ValueError('Incomplete K2 OOF mean predictions')
    quadratic = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression())
    quadratic.fit(oof.to_numpy()[:,None], targets.loc[train.index,TARGET])
    reg = make_xgb(params, config, seed, trees, threads)
    reg.fit(X.loc[train.index], means)
    outer_mean = reg.predict(X.loc[test.index]).astype(float)
    pred = quadratic.predict(outer_mean[:,None])
    if not np.isfinite(pred).all():
        raise ValueError('Invalid K2 predictions')
    audit = pd.DataFrame({'sequence_id': train.index, 'inner_fold': train.inner_fold.to_numpy(),
                          'oof_predicted_doctoravg': oof.to_numpy()})
    return pred, outer_mean, audit


def run_experiment(folds, targets, X, config, threads=2, only=None):
    if (not X.index.is_unique or set(X.index)!=set(targets.index) or not X.columns.is_unique
            or list(X.columns)!=config['feature_columns'] or not all(c.startswith(('fhr_','ua_','afm_')) for c in X)
            or config['high_quantile']!=.8 or np.isinf(X.to_numpy(float)).any()):
        raise ValueError('Invalid shared signal inputs')
    preds, scores, search, audits = [],[],[],[]
    for (r,o),split in folds.groupby(FOLD,sort=True):
        if only is not None and (r,o) not in only:
            continue
        tr=split[split.outer_role.eq('train')].set_index('sequence_id')
        te=split[split.outer_role.eq('test')].set_index('sequence_id')
        seed=int(split.seed.iloc[0]); meta=dict(repeat=int(r),outer_fold=int(o),seed=seed)
        inner,a,b,cuts=range_parts(tr,te,targets)
        start=perf_counter()
        direct,settings,details=fit_target(X,inner,a,te.index,TARGET,config,seed,threads)
        direct_seconds=perf_counter()-start
        start=perf_counter()
        k2,means,audit=k2_range(X,tr,te,targets,config,seed,threads)
        k2_seconds=perf_counter()-start
        search.extend(dict(**meta,**row) for row in details)
        audits.append(audit.assign(**meta))
        truth=b[TARGET].to_numpy(); base=float(a[TARGET].mean())
        for model,values,extra,seconds in [('K0',np.full(len(te),base),{},0.),('K2',k2,{},k2_seconds),
                                          ('XGBoost',direct,settings,direct_seconds)]:
            block=te.reset_index()[KEYS].assign(**meta,scenario='A',reader='',model=model,target=TARGET,
                    y_true=truth,y_pred=values,y_score=values,baseline_pred=base,
                    predicted_doctoravg=means if model=='K2' else np.nan)
            for pct in PERCENT:
                high=b[f'{TARGET}_high_{pct}'].to_numpy()
                block[f'high_{pct}']=high
                scores.append(dict(**meta,model=model,target=TARGET,upper_pct=pct,cutoff=cuts[round(1-pct/100,1)],
                                   train_size=len(tr),test_size=len(te),positives=int(high.sum()),
                                   **extra,fit_predict_seconds=seconds,**score_predictions(truth,high,values)))
            block['D_high']=block.high_20
            preds.append(block)
        print(f'D_range repeat={r} fold={o}: {settings["trees"]} trees; inner MAE={settings["inner_mae"]:.6f}',flush=True)
    if not preds:
        raise ValueError('No requested folds')
    return pd.concat(preds,ignore_index=True),pd.DataFrame(scores),pd.DataFrame(search),pd.concat(audits,ignore_index=True)


def validate_outputs(p,f,s,audit,folds,targets,config,only=None):
    expected=set(folds.groupby(FOLD).groups) if only is None else set(only)
    grid=list(product(config['learning_rates'],config['max_depths']))
    if (set(p.model)!=set(MODELS) or set(p.target)!={TARGET} or not p.scenario.eq('A').all()
            or not p.reader.fillna('').eq('').all() or not np.isfinite(p[['y_true','y_pred','y_score','baseline_pred']]).all().all()
            or not np.array_equal(p.y_pred,p.y_score) or p.duplicated(['model',*FOLD,'sequence_id']).any()
            or f.duplicated(['model',*FOLD,'upper_pct']).any() or len(f)!=len(expected)*len(MODELS)*len(PERCENT)
            or len(s)!=len(expected)*len(grid)*3 or set(p.groupby(FOLD).groups)!=expected
            or set(f.groupby(FOLD).groups)!=expected or set(s.groupby(FOLD).groups)!=expected
            or set(audit.groupby(FOLD).groups)!=expected):
        raise ValueError('Wrong output coverage/schema')
    for (r,o),split in folds.groupby(FOLD):
        if (r,o) not in expected: continue
        tr=split[split.outer_role.eq('train')].set_index('sequence_id')
        te=split[split.outer_role.eq('test')].set_index('sequence_id')
        _,a,b,cuts=range_parts(tr,te,targets)
        z=audit[(audit.repeat==r)&(audit.outer_fold==o)].set_index('sequence_id')
        if (not z.index.is_unique or set(z.index)!=set(tr.index) or not np.isfinite(z.oof_predicted_doctoravg).all()
                or not z.loc[tr.index,'inner_fold'].astype(int).eq(tr.inner_fold.astype(int)).all()
                or not z.seed.eq(split.seed.iloc[0]).all()):
            raise ValueError('K2 OOF coverage mismatch')
        h=s[(s.repeat==r)&(s.outer_fold==o)]
        if set(zip(h.grid_id,h.inner_fold))!=set(product(range(len(grid)),(1,2,3))) or not np.isfinite(h.inner_mae).all() or not h.best_trees.between(1,config['max_trees']).all():
            raise ValueError('Incomplete or invalid inner grid')
        for i,(rate,depth) in enumerate(grid):
            q=h[h.grid_id.eq(i)]
            if len(q)!=3 or not q.learning_rate.eq(rate).all() or not q.max_depth.eq(depth).all():
                raise ValueError('Grid mismatch')
        best=h.groupby('grid_id').inner_mae.mean().idxmin(); chosen=h[h.grid_id.eq(best)]
        if not h.selected.eq(h.grid_id.eq(best)).all(): raise ValueError('Incorrect selection')
        for model in MODELS:
            g=p[(p.repeat==r)&(p.outer_fold==o)&p.model.eq(model)].set_index('sequence_id')
            if set(g.index)!=set(te.index) or len(g)!=len(te): raise ValueError('Test keys mismatch')
            g=g.loc[te.index]
            if not g.source_record_group.eq(te.source_record_group).all() or not g.seed.eq(split.seed.iloc[0]).all(): raise ValueError('Group/seed mismatch')
            np.testing.assert_allclose(g.y_true,b[TARGET],atol=1e-10,rtol=0)
            np.testing.assert_allclose(g.baseline_pred,a[TARGET].mean(),atol=1e-10,rtol=0)
            np.testing.assert_array_equal(g.D_high,g.high_20)
            if model=='K0': np.testing.assert_allclose(g.y_pred,a[TARGET].mean(),atol=1e-10,rtol=0)
            if model=='K2':
                q=make_pipeline(PolynomialFeatures(2,include_bias=False),LinearRegression())
                q.fit(z.loc[tr.index,'oof_predicted_doctoravg'].to_numpy()[:,None],a[TARGET])
                np.testing.assert_allclose(g.y_pred,q.predict(g.predicted_doctoravg.to_numpy()[:,None]),atol=1e-8,rtol=0)
            for pct in PERCENT:
                np.testing.assert_array_equal(g[f'high_{pct}'],b[f'{TARGET}_high_{pct}'])
                row=f[(f.repeat==r)&(f.outer_fold==o)&f.model.eq(model)&f.upper_pct.eq(pct)].iloc[0]
                check=score_predictions(g.y_true,g[f'high_{pct}'],g.y_pred)
                check.update(cutoff=cuts[round(1-pct/100,1)],train_size=len(tr),test_size=len(te),positives=g[f'high_{pct}'].sum())
                for key,value in check.items(): np.testing.assert_allclose(row[key],value,atol=1e-10,rtol=0,equal_nan=True)
                if model=='XGBoost':
                    np.testing.assert_allclose([row.grid_id,row.trees,row.inner_mae,row.learning_rate,row.max_depth],
                        [best,int(chosen.best_trees.median()),chosen.inner_mae.mean(),chosen.learning_rate.iloc[0],chosen.max_depth.iloc[0]],atol=1e-10,rtol=0)


def summarize(p,f,n_boot=2000,seed=42):
    """Shared group multiplicities across models, folds and threshold definitions."""
    groups=pd.Index(sorted(p.source_record_group.unique())); n=len(groups)
    if n<2 or n_boot<2: raise ValueError('Insufficient bootstrap sample')
    rng=np.random.default_rng(seed)
    counts=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for _ in range(n_boot)],dtype=np.int32)
    rows,comparisons,draws=[],[],{}
    expected_keys=None
    for model in MODELS:
        frame=p[p.model.eq(model)].sort_values(MATCH).reset_index(drop=True)
        if expected_keys is None: expected_keys=frame[MATCH].copy()
        elif not expected_keys.equals(frame[MATCH]): raise ValueError('Model keys differ')
        codes=groups.get_indexer(frame.source_record_group)
        for pct in PERCENT:
            frame['D_high']=frame[f'high_{pct}']; parts=list(frame.groupby(FOLD))
            boot=np.zeros((n_boot,4))
            for _,g in parts:
                for i in range(0,n_boot,128):
                    w=counts[i:i+128,codes[g.index]]
                    boot[i:i+len(w)]+=resampled_metrics(g,w)
            boot/=len(parts)
            point=f[f.model.eq(model)&f.upper_pct.eq(pct)][list(METRICS)].mean(skipna=False).to_numpy(float)
            draws[f'{model}_{pct}']=boot
            for j,m in enumerate(METRICS): rows.append(dict(target=TARGET,model=model,upper_pct=pct,metric=m,estimate=point[j],**interval(point[j],boot[:,j])))
    summary=pd.DataFrame(rows)
    for pct in PERCENT:
        for j,m in enumerate(METRICS):
            q=summary[summary.upper_pct.eq(pct)&summary.metric.eq(m)].set_index('model').estimate
            delta=q.XGBoost-q.K2
            d=draws[f'XGBoost_{pct}'][:,j]-draws[f'K2_{pct}'][:,j]
            comparisons.append(dict(target=TARGET,upper_pct=pct,metric=m,contrast='XGBoost minus K2',estimate=delta,**interval(delta,d)))
    return summary,pd.DataFrame(comparisons),draws


def main():
    parser=argparse.ArgumentParser(description=__doc__); add_input_arguments(parser)
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--pilot',action='store_true');mode.add_argument('--full',action='store_true')
    parser.add_argument('--threads',type=int,default=2);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists() or args.threads<1: parser.error('Use a fresh output directory and positive threads')
    baseline=json.loads((ROOT/'results/stage-6-full-grid/run.json').read_text())
    if not baseline.get('full_grid'): raise ValueError('Full-grid reference required')
    hashes,modes=verify_input_hashes(args,baseline['hashes'])
    folds,targets,X=load_shared_inputs(args);config=json.loads(args.config.read_text(encoding='utf-8'))
    only={(1,1)} if args.pilot else None
    args.output.mkdir(parents=True,exist_ok=False);record=args.output/'run.json'
    manifest=dict(complete=False,pilot=args.pilot,target=TARGET,scenario='A',models=MODELS,upper_pct=PERCENT,threads=args.threads,config=config,
                  input_hashes=hashes,hash_verification=modes,xgboost=xgb.__version__,**versions(),
                  implementation_sha256={name:sha256(Path(__file__).with_name(name)) for name in ('mine_range.py','mine_h4.py','mine_sensitivity.py','feasibility.py','stage7_table.py','mine_budget_inference.py')},
                  selection='inner MAE full grid; median best trees; first exact tie',k2='inner OOF mean prediction then quadratic mapping to range; outer refit',bootstrap_seed=42)
    record.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    p,f,s,a=run_experiment(folds,targets,X,config,args.threads,only);validate_outputs(p,f,s,a,folds,targets,config,only)
    p.to_csv(args.output/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0});f.to_csv(args.output/'fold_metrics.csv',index=False);s.to_csv(args.output/'inner_search.csv',index=False);a.to_csv(args.output/'k2_oof_means.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    if args.full:
        summary,comp,draws=summarize(p,f);summary.to_csv(args.output/'model_summary.csv',index=False);comp.to_csv(args.output/'paired_comparison.csv',index=False);np.savez_compressed(args.output/'bootstrap_draws.npz',**draws)
        print(summary[summary.upper_pct.eq(20)].to_string(index=False));print(comp.to_string(index=False))
    manifest.update(complete=True,n_outer_folds=p[FOLD].drop_duplicates().shape[0],n_predictions=len(p),n_inner_search=len(s),n_k2_oof=len(a),bootstrap_draws=0 if args.pilot else 2000,
                    files={x.name:sha256(x) for x in args.output.iterdir() if x!=record})
    record.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8');print('D_range pilot complete (not formal evidence)' if args.pilot else 'D_range full experiment complete',args.output,flush=True)


if __name__=='__main__': main()
