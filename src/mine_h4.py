"""Nested signal-only XGBoost evaluation of raw and bias-adjusted disagreement.

Biases and cutoffs are fitted separately inside every training partition.
The direct XGBoost family is preselected (S4); test scores never select settings.
This module does not modify any shared model or existing prediction file.
"""
import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

from .evaluation_metrics import score_predictions
from .feasibility import make_xgb
from .group_bootstrap import _prepare, _weighted_mean
from .mine_feasibility import (add_input_arguments, load_shared_inputs, sha256,
                               verify_input_hashes, versions)
from .mine_sensitivity import prepare_split
from .split_data import ROOT, KEYS
from .stage7_table import resampled_metrics

TARGETS = ('D_SD', 'D_adj')
FOLD = ['repeat', 'outer_fold']
MATCH = [*FOLD, *KEYS, 'seed']
METRICS = ('mae', 'rmse', 'spearman', 'pr_auc_ap', 'mean_disagreement',
           'mean_baseline_mae', 'mean_baseline_rmse', 'mae_skill', 'rmse_skill')


def build_partitions(train, test, targets):
    """Return fold-local targets. Inner targets never use the outer-test rows."""
    inner_parts, records = [], []
    for inner in (1, 2, 3):
        valid = train.inner_fold.eq(inner)
        a, b, bias, cuts = prepare_split(targets.loc[train.index[~valid]],
                                          targets.loc[train.index[valid]])
        inner_parts.append((inner, a, b))
        records.append(bias_row(inner, a, b, bias, cuts))
    a, b, bias, cuts = prepare_split(targets.loc[train.index], targets.loc[test.index])
    records.append(bias_row(0, a, b, bias, cuts))
    return inner_parts, a, b, records


def bias_row(inner, a, b, bias, cuts):
    return dict(inner_fold=inner, train_size=len(a), eval_size=len(b),
                **{f'bias_{name}': float(v) for name, v in bias.items()},
                **{f'{t}_cutoff': cuts[t][.8] for t in TARGETS},
                **{f'{t}_train_mean': float(a[t].mean()) for t in TARGETS},
                **{f'{t}_eval_mean': float(b[t].mean()) for t in TARGETS})


def fit_target(X, inner_parts, a, test_ids, target, config, seed, threads):
    """Fit each grid member on local inner targets; refit on outer-train targets."""
    grid = [dict(learning_rate=r, max_depth=d)
            for r, d in product(config['learning_rates'], config['max_depths'])]
    if not grid or not inner_parts:
        raise ValueError('Empty inner search')
    search, best = [], None
    for grid_id, params in enumerate(grid):
        losses, rounds = [], []
        for inner, tr, va in inner_parts:
            model = make_xgb(params, config, seed, config['max_trees'], threads,
                             config['early_stopping_rounds'])
            model.fit(X.loc[tr.index], tr[target],
                      eval_set=[(X.loc[va.index], va[target])], verbose=False)
            loss = float(mean_absolute_error(va[target], model.predict(X.loc[va.index])))
            trees = int(model.best_iteration + 1)
            if not np.isfinite(loss) or not 1 <= trees <= config['max_trees']:
                raise ValueError('Invalid inner search result')
            losses.append(loss)
            rounds.append(trees)
            search.append(dict(grid_id=grid_id, inner_fold=inner, **params,
                               inner_mae=loss, best_trees=trees))
        candidate = (float(np.mean(losses)), grid_id, int(np.median(rounds)), params)
        if best is None or candidate[0] < best[0]:
            best = candidate
    loss, best_id, trees, params = best
    for row in search:
        row['selected'] = row['grid_id'] == best_id
    model = make_xgb(params, config, seed, trees, threads)
    model.fit(X.loc[a.index], a[target])
    pred = np.asarray(model.predict(X.loc[test_ids]), dtype=float)
    if pred.shape != (len(test_ids),) or not np.isfinite(pred).all():
        raise ValueError('Invalid held-out predictions')
    return pred, dict(**params, trees=trees, inner_mae=loss, grid_id=best_id), search


def run_experiment(folds, targets, X, config, threads=2, only_folds=None):
    if not X.index.is_unique or set(X.index) != set(targets.index):
        raise ValueError('Feature/target alignment mismatch')
    if not X.columns.is_unique or list(X.columns) != config['feature_columns']:
        raise ValueError('Only the reviewed feature allowlist is permitted')
    if any(not c.startswith(('fhr_', 'ua_', 'afm_')) for c in X.columns):
        raise ValueError('Non-signal feature detected')
    if config['high_quantile'] != .8:
        raise ValueError('Expected the primary 80th-percentile cutoff')
    pred, metrics, search, biases = [], [], [], []
    for (repeat, outer), split in folds.groupby(FOLD, sort=True):
        if only_folds is not None and (repeat, outer) not in only_folds:
            continue
        train = split[split.outer_role.eq('train')].set_index('sequence_id')
        test = split[split.outer_role.eq('test')].set_index('sequence_id')
        seed = int(split.seed.iloc[0])
        inner, a, b, bias = build_partitions(train, test, targets)
        meta = dict(repeat=int(repeat), outer_fold=int(outer), seed=seed)
        biases.extend(dict(**meta, **row) for row in bias)
        for target in TARGETS:
            start = perf_counter()
            prediction, settings, details = fit_target(X, inner, a, test.index, target,
                                                        config, seed, threads)
            y, high = b[target].to_numpy(), b[f'{target}_high_20'].to_numpy()
            baseline = float(a[target].mean())
            block = test.reset_index()[KEYS].assign(**meta, scenario='A', reader='',
                        model='XGBoost', target=target, y_true=y, D_high=high,
                        y_pred=prediction, y_score=prediction, baseline_pred=baseline)
            pred.append(block)
            metrics.append(dict(**meta, target=target, model='XGBoost', **settings,
                    train_size=len(a), test_size=len(b), cutoff=float(a[target].quantile(.8)),
                    fit_predict_seconds=perf_counter()-start,
                    **score_predictions(y, high, prediction), mean_disagreement=float(y.mean()),
                    mean_baseline_mae=float(np.mean(abs(y-baseline))),
                    mean_baseline_rmse=float(np.sqrt(np.mean((y-baseline)**2)))))
            search.extend(dict(**meta, target=target, **row) for row in details)
            print(f'{target} repeat={repeat} fold={outer}: {settings["trees"]} trees; '
                  f'inner MAE={settings["inner_mae"]:.6f}', flush=True)
    if not pred:
        raise ValueError('No requested folds')
    return pd.concat(pred, ignore_index=True), pd.DataFrame(metrics), pd.DataFrame(search), pd.DataFrame(biases)


def validate_outputs(p, f, s, b, folds, targets, config, only_folds=None):
    """Validate coverage, cutoffs, bias estimates, metrics and the selected grid."""
    expected_pairs = set(folds.groupby(FOLD).groups) if only_folds is None else set(only_folds)
    if set(p.target) != set(TARGETS) or set(f.target) != set(TARGETS):
        raise ValueError('Missing target')
    if not p.scenario.eq('A').all() or not p.reader.fillna('').eq('').all():
        raise ValueError('Expected signal-only Scenario A')
    if not p.model.eq('XGBoost').all() or not np.array_equal(p.y_pred, p.y_score):
        raise ValueError('Unexpected model or scores')
    grid = list(product(config['learning_rates'], config['max_depths']))
    if (len(f) != len(expected_pairs)*2 or len(s) != len(f)*len(grid)*3 or
            len(b) != len(expected_pairs)*4 or p.duplicated(['target', *FOLD, 'sequence_id']).any()):
        raise ValueError('Unexpected output coverage')
    for (r, o), split in folds.groupby(FOLD, sort=True):
        if (r, o) not in expected_pairs:
            continue
        train = split[split.outer_role.eq('train')].set_index('sequence_id')
        test = split[split.outer_role.eq('test')].set_index('sequence_id')
        _, a, ev, expected_bias = build_partitions(train, test, targets)
        obs = b[(b.repeat==r)&(b.outer_fold==o)].sort_values('inner_fold')
        exp = pd.DataFrame(expected_bias).sort_values('inner_fold')
        np.testing.assert_allclose(obs[exp.columns], exp, atol=1e-10, rtol=0)
        for target in TARGETS:
            g = p[(p.target==target)&(p.repeat==r)&(p.outer_fold==o)].set_index('sequence_id')
            if set(g.index) != set(test.index) or len(g) != len(test):
                raise ValueError('Outer test keys differ')
            g = g.loc[test.index]
            if not g.source_record_group.eq(test.source_record_group).all() or not g.seed.eq(split.seed.iloc[0]).all():
                raise ValueError('Group or seed mismatch')
            np.testing.assert_allclose(g.y_true, ev[target], atol=1e-10, rtol=0)
            np.testing.assert_array_equal(g.D_high, ev[f'{target}_high_20'])
            np.testing.assert_allclose(g.baseline_pred, a[target].mean(), atol=1e-10, rtol=0)
            row = f[(f.target==target)&(f.repeat==r)&(f.outer_fold==o)].iloc[0]
            check = score_predictions(g.y_true, g.D_high, g.y_pred)
            check.update(cutoff=a[target].quantile(.8), train_size=len(a), test_size=len(ev),
                         mean_disagreement=g.y_true.mean(),
                         mean_baseline_mae=abs(g.y_true-g.baseline_pred).mean(),
                         mean_baseline_rmse=np.sqrt(((g.y_true-g.baseline_pred)**2).mean()))
            for name, value in check.items():
                np.testing.assert_allclose(row[name], value, atol=1e-10, rtol=0, equal_nan=True)
            h = s[(s.target==target)&(s.repeat==r)&(s.outer_fold==o)]
            if set(zip(h.grid_id,h.inner_fold)) != set(product(range(len(grid)),(1,2,3))) or len(h)!=len(grid)*3:
                raise ValueError('Incomplete inner grid')
            for i, (rate, depth) in enumerate(grid):
                z=h[h.grid_id.eq(i)]
                if not z.learning_rate.eq(rate).all() or not z.max_depth.eq(depth).all():
                    raise ValueError('Grid settings differ')
            if not np.isfinite(h.inner_mae).all() or not h.best_trees.between(1,config['max_trees']).all():
                raise ValueError('Invalid search results')
            best = h.groupby('grid_id').inner_mae.mean().idxmin()
            chosen = h[h.grid_id.eq(best)]
            if not h.selected.eq(h.grid_id.eq(best)).all() or row.grid_id!=best or row.trees!=int(chosen.best_trees.median()):
                raise ValueError('Incorrect inner-only selection')
            np.testing.assert_allclose([row.inner_mae,row.learning_rate,row.max_depth],
                    [chosen.inner_mae.mean(),chosen.learning_rate.iloc[0],chosen.max_depth.iloc[0]],atol=1e-10,rtol=0)
    expected_n = sum(int(g.outer_role.eq('test').sum()) for k,g in folds.groupby(FOLD) if k in expected_pairs)
    if len(p)!=len(TARGETS)*expected_n:
        raise ValueError('Extra predictions')
    if only_folds is None:
        for _, g in p.groupby('target'):
            _prepare(g)


def add_skill(a):
    """Skill is one minus the ratio of macro model error to macro mean-baseline error."""
    with np.errstate(invalid='ignore', divide='ignore'):
        mae = 1-a[...,0]/a[...,5]
        rmse = 1-a[...,1]/a[...,6]
    return np.concatenate([a, np.stack([mae,rmse],axis=-1)],axis=-1)


def bootstrap_summary(p, f, n_boot=2000, seed=42):
    """Synchronized source-group bootstrap across target definitions and repeats."""
    if n_boot<2:
        raise ValueError('At least two draws')
    groups = pd.Index(sorted(p.source_record_group.unique()))
    if len(groups)<2:
        raise ValueError('At least two source groups')
    rng=np.random.default_rng(seed)
    counts=np.array([np.bincount(rng.integers(len(groups),size=len(groups)),minlength=len(groups))
                     for _ in range(n_boot)],dtype=np.int32)
    observed, samples = {}, {}
    names=METRICS[:7]
    expected_keys=None
    for target in TARGETS:
        frame=p[p.target.eq(target)].sort_values(MATCH).reset_index(drop=True)
        if expected_keys is None:
            expected_keys=frame[MATCH].copy()
        elif not expected_keys.equals(frame[MATCH]):
            raise ValueError('Cross-target test keys differ')
        total=np.zeros((n_boot,len(names)))
        parts=list(frame.groupby(FOLD,sort=True))
        codes=groups.get_indexer(frame.source_record_group)
        for _, part in parts:
            y=part.y_true.to_numpy(float); e=y-part.baseline_pred.to_numpy(float)
            for start in range(0,n_boot,128):
                w=counts[start:start+128,codes[part.index]]
                total[start:start+len(w)] += np.column_stack([
                    resampled_metrics(part,w), _weighted_mean(w,y),
                    _weighted_mean(w,abs(e)), np.sqrt(_weighted_mean(w,e**2))])
        observed[target]=add_skill(f.loc[f.target.eq(target),list(names)].mean(skipna=False).to_numpy(float))
        samples[target]=add_skill(total/len(parts))
    rows=[]; delta=[]
    def record(point, values):
        valid=values[np.isfinite(values)]
        ok=np.isfinite(point) and len(valid)>=max(2,int(np.ceil(.95*n_boot)))
        lo,hi=np.quantile(valid,[.025,.975]) if ok else (np.nan,np.nan)
        return dict(estimate=point,ci_low=lo,ci_high=hi,n_valid=len(valid),n_boot=n_boot,ci_available=bool(ok))
    for t in TARGETS:
        for i,name in enumerate(METRICS):
            rows.append(dict(target=t,metric=name,**record(observed[t][i],samples[t][:,i])))
    # Unlike raw error differences across target scales, skill/AP/rho contrasts are interpretable
    # as comparisons of remaining prediction performance (not identical outcomes).
    for name in ('spearman','pr_auc_ap','mae_skill','rmse_skill'):
        i=METRICS.index(name)
        delta.append(dict(metric=name,contrast='D_adj minus D_SD',
                     **record(observed['D_adj'][i]-observed['D_SD'][i],
                              samples['D_adj'][:,i]-samples['D_SD'][:,i])))
    i=METRICS.index('mean_disagreement')
    with np.errstate(divide='ignore',invalid='ignore'):
        reduction=100*(1-samples['D_adj'][:,i]/samples['D_SD'][:,i])
        reduction_point=100*(1-observed['D_adj'][i]/observed['D_SD'][i])
    delta.append(dict(metric='mean_disagreement_reduction_pct',contrast='100*(1-D_adj/D_SD)',
                      **record(reduction_point,reduction)))
    samples['mean_disagreement_reduction_pct']=reduction
    return pd.DataFrame(rows),pd.DataFrame(delta),samples


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument('--output',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilot',action='store_true',help='One outer fold, full inner grid; no formal intervals')
    mode.add_argument('--full',action='store_true',help='All 15 outer folds and 2000 bootstrap draws')
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    if args.output.exists() or args.threads<1:
        parser.error('Use a fresh output directory and positive thread count')
    baseline=json.loads((ROOT/'results/stage-6-full-grid/run.json').read_text())
    if not baseline.get('full_grid'):
        raise ValueError('Expected the approved full-grid reference inputs')
    hashes,modes=verify_input_hashes(args,baseline['hashes'])
    folds,targets,X=load_shared_inputs(args)
    config=json.loads(args.config.read_text(encoding='utf-8'))
    only={(1,1)} if args.pilot else None
    args.output.mkdir(parents=True,exist_ok=False)
    path=args.output/'run.json'
    manifest=dict(complete=False,pilot=args.pilot,targets=list(TARGETS),model='preselected direct XGBoost (S4)',
                  selection='minimum mean inner MAE; first grid item wins exact ties; median best trees',
                  bias='separate inner and outer training-partition mean(reader-row_mean)',
                  high_quantile=.8,threads=args.threads,config=config,input_hashes=hashes,
                  hash_verification=modes,implementation_sha256=sha256(__file__),
                  xgboost=xgb.__version__,**versions())
    path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    p,f,s,b=run_experiment(folds,targets,X,config,args.threads,only)
    validate_outputs(p,f,s,b,folds,targets,config,only)
    p.to_csv(args.output/'predictions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    f.to_csv(args.output/'fold_metrics.csv',index=False)
    s.to_csv(args.output/'inner_search.csv',index=False)
    b.to_csv(args.output/'bias_diagnostics.csv',index=False)
    if args.full:
        summary,comparison,draws=bootstrap_summary(p,f)
        summary.to_csv(args.output/'model_summary.csv',index=False)
        comparison.to_csv(args.output/'target_comparison.csv',index=False)
        np.savez_compressed(args.output/'bootstrap_draws.npz',**draws)
        print(summary.to_string(index=False))
        print(comparison.to_string(index=False))
    manifest.update(complete=True,n_outer_folds=int(f[FOLD].drop_duplicates().shape[0]),
                    n_predictions=len(p),n_inner_search=len(s),n_bias_diagnostics=len(b),
                    bootstrap_draws=0 if args.pilot else 2000,bootstrap_seed=42,
                    interval_note='Fixed predictions; percentile intervals, >=95% valid; matched group draws across targets',
                    skill='1 - macro model error / macro training-mean baseline error',
                    files={file.name:sha256(file) for file in args.output.iterdir() if file.name!='run.json'})
    path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print('H4 pilot complete (not formal evidence)' if args.pilot else 'H4 full experiment complete',args.output,flush=True)


if __name__=='__main__':
    main()
