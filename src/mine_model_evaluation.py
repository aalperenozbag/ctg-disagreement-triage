"""Validate all Scenario A linear-model predictions and compute group CIs.

Uses the existing Turn 1 bootstrap helpers. Resamples source groups jointly
across repeats, keeping each held-out fold intact. CIs condition on the saved
predictions; they do not account for re-training or external validation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

if __package__:
    from .group_bootstrap import _prepare, _fold_scores, _weighted_mean
    from .mine_feasibility import (add_input_arguments, expected_test_rows, load_shared_inputs,
        verify_input_hashes, sha256, versions, TEST_KEY)
    from .mine_linear_models import ALPHAS, MODELS, predict_raters
    from .evaluation_metrics import score_predictions, calculate_pr_auc
    from .budget_metrics import budget_curve
else:
    from group_bootstrap import _prepare, _fold_scores, _weighted_mean
    from mine_feasibility import (add_input_arguments, expected_test_rows, load_shared_inputs,
        verify_input_hashes, sha256, versions, TEST_KEY)
    from mine_linear_models import ALPHAS, MODELS, predict_raters
    from evaluation_metrics import score_predictions, calculate_pr_auc
    from budget_metrics import budget_curve

METRICS = ['mae', 'rmse', 'spearman', 'pr_auc_ap', 'brier']
FOLD_KEY = ['model', 'repeat', 'outer_fold']


def check_close(a, b, name):
    if not np.allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=True):
        raise ValueError(f'Mismatch: {name}')


def validate_outputs(p, saved, search, folds, targets):
    expected = expected_test_rows(folds, targets)
    if set(p.model) != set(MODELS) or len(p) != len(expected)*len(MODELS):
        raise ValueError('Unexpected model set or prediction count')
    if not p.scenario.eq('A').all() or not p.reader.fillna('').eq('').all():
        raise ValueError('Expected only Scenario A')
    rows = []
    for model, block in p.groupby('model'):
        _prepare(block)  # checks duplicate predictions, repeats, groups, finite inputs
        logistic = model == 'Logistic'
        if not block.target.eq('D_high' if logistic else 'D_SD').all():
            raise ValueError('Wrong target')
        match = expected.merge(block, on=TEST_KEY, how='outer', validate='one_to_one',
                               suffixes=('_expected', '_actual'), indicator=True)
        if not match._merge.eq('both').all():
            raise ValueError('Outer test coverage differs from shared folds')
        check_close(match.D_high_actual, match.D_high_expected, 'D_high')
        check_close(match.y_true_actual, match.D_high_expected if logistic else match.y_true_expected, 'truth')
        check_close(block.y_pred, block.y_score, 'ranking scores')
        if logistic:
            if not block.probability.between(0, 1).all():
                raise ValueError('Invalid logistic probabilities')
            check_close(block.y_pred, block.probability, 'probabilities')
        if model == 'Ridge_Raters':
            check_close(block.S5, predict_raters(block[['predicted_doctor1','predicted_doctor2','predicted_doctor3']]), 'S5')
            check_close(block.S5, block.y_pred, 'S5 predictions')
        for (r, f), g in block.groupby(['repeat', 'outer_fold']):
            metrics = (dict(mae=np.nan, rmse=np.nan, spearman=np.nan,
                       pr_auc_ap=calculate_pr_auc(g.D_high, g.y_score),
                       brier=brier_score_loss(g.D_high, g.probability)) if logistic else
                       dict(**score_predictions(g.y_true, g.D_high, g.y_pred), brier=np.nan))
            # Budget infrastructure smoke check only, not a strategy experiment.
            curve = budget_curve(g.D_high, g.y_score, g.sequence_id)
            if not curve.recall_at_k.dropna().is_monotonic_increasing:
                raise ValueError('Invalid nested top-k recall')
            rows.append(dict(model=model, repeat=r, outer_fold=f, test_size=len(g), **metrics))
    calculated = pd.DataFrame(rows)
    joined = calculated.merge(saved, on=FOLD_KEY, how='outer', validate='one_to_one',
                              suffixes=('_calc', '_saved'), indicator=True)
    if not joined._merge.eq('both').all():
        raise ValueError('Fold metric coverage mismatch')
    for name in ['test_size', *METRICS]:
        check_close(joined[name+'_calc'], joined[name+'_saved'], name)
    if not np.isfinite(saved.fit_predict_seconds).all() or (saved.fit_predict_seconds < 0).any():
        raise ValueError('Invalid runtime')
    expected_heads = {'Ridge': {'D_SD'}, 'Logistic': {'D_high'}, 'Ridge_Raters': {'doctor1','doctor2','doctor3'}}
    for (r, f), fold in folds.groupby(['repeat','outer_fold']):
        tr = fold[fold.outer_role.eq('train')]
        m = saved[(saved.repeat == r) & (saved.outer_fold == f)]
        s = search[(search.repeat == r) & (search.outer_fold == f)]
        check_close(m.cutoff, targets.loc[tr.sequence_id, 'D_SD'].quantile(.8), 'outer cutoff')
        check_close(m.train_size, len(tr), 'train size')
        check_close(m.seed, fold.seed.iloc[0], 'seed')
        check_close(s.seed, fold.seed.iloc[0], 'search seed')
        if len(s) != 60 or set(s.model) != set(MODELS):
            raise ValueError('Incomplete inner grid')
        for model, heads in expected_heads.items():
            sub = s[s.model.eq(model)]
            settings = json.loads(m.loc[m.model.eq(model), 'settings'].iloc[0])
            if set(sub['head']) != heads or set(settings) != heads:
                raise ValueError('Incomplete model heads')
            for head, h in sub.groupby('head'):
                if set(zip(h.alpha, h.inner_fold)) != {(a,i) for a in ALPHAS for i in (1,2,3)} or len(h) != 12 or not np.isfinite(h.score).all():
                    raise ValueError('Incomplete inner alpha grid')
                logistic = model == 'Logistic'
                means = h.groupby('alpha').score.mean()
                best = means.idxmax() if logistic else means.idxmin()
                if not h.metric.eq('pr_auc_ap' if logistic else 'mae').all() or not h.selected.eq(h.alpha.eq(best)).all() or settings[head]['alpha'] != best:
                    raise ValueError('Incorrect alpha selection')
                if logistic:
                    check_close(settings[head]['C'], 1/best, 'logistic C')
                    for i, inner in h.groupby('inner_fold'):
                        check_close(inner.inner_cutoff, targets.loc[tr.loc[tr.inner_fold.ne(i),'sequence_id'],'D_SD'].quantile(.8), 'inner cutoff')
                elif h.inner_cutoff.notna().any():
                    raise ValueError('Unexpected regression cutoff')
    if len(search) != len(saved)*20:
        raise ValueError('Unexpected extra search rows')
    return calculated


def group_intervals(table, n_boot=2000, seed=42, batch_size=32):
    """Marginal percentile CIs, equal fold weights, identical group draw seed."""
    frame = _prepare(table).sort_values(['repeat','outer_fold','sequence_id']).reset_index(drop=True)
    logistic = frame.model.iloc[0] == 'Logistic'
    names = ('pr_auc_ap', 'brier') if logistic else tuple(METRICS[:-1])
    frame = frame.rename(columns={'y_pred':'y_pred_model','y_score':'y_score_model'})
    codes, groups = pd.factorize(frame.source_record_group, sort=True)
    parts = [(g,codes[g.index]) for _,g in frame.groupby(['repeat','outer_fold'])]
    if n_boot < 2 or len(groups) < 2:
        raise ValueError('Need at least two groups and bootstrap draws')
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0,n_boot,batch_size):
        size = min(batch_size,n_boot-start)
        counts = np.array([np.bincount(rng.integers(len(groups),size=len(groups)), minlength=len(groups)) for _ in range(size)])
        total = np.zeros((size,len(names)))
        for g, code in parts:
            w = counts[:,code]
            if logistic:
                ap = _fold_scores(w,g,'model',('pr_auc_ap',))
                brier = _weighted_mean(w,(g.D_high.to_numpy()-g.y_score_model.to_numpy())**2)
                total += np.column_stack([ap[:,0],brier])
            else:
                total += _fold_scores(w,g,'model',names)
        samples.append(total/len(parts))
    samples = np.vstack(samples)
    rows = []
    for i,name in enumerate(names):
        valid = samples[np.isfinite(samples[:,i]),i]
        low, high = np.quantile(valid,[.025,.975]) if len(valid)>=max(2,np.ceil(.95*n_boot)) else (np.nan,np.nan)
        rows.append(dict(model=frame.model.iloc[0],metric=name,ci_low=low,ci_high=high,n_valid=len(valid),n_boot=n_boot,seed=seed,n_groups=len(groups),n_outer_folds=len(parts)))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--m2-manifest',type=Path,default=Path('results/stage-6-full-grid/run.json'))
    args=parser.parse_args()
    directory=args.model_dir
    ci_path, validation_path = directory/'model_confidence_intervals.csv',directory/'validation.json'
    if ci_path.exists() or validation_path.exists():
        parser.error('Validation already exists; use a fresh run directory')
    run=json.loads((directory/'run.json').read_text(encoding='utf-8'))
    m2=json.loads(args.m2_manifest.read_text(encoding='utf-8'))
    if not m2['full_grid'] or run['status']!='all_outer_folds' or run['n_outer_folds']!=15:
        raise ValueError('Expected full-grid M2 data and all outer folds')
    _,modes=verify_input_hashes(args,m2['hashes'])
    verify_input_hashes(args,run['input_hashes'])
    folds,targets,features=load_shared_inputs(args)
    p=pd.read_csv(directory/'predictions.csv.gz')
    saved=pd.read_csv(directory/'fold_metrics.csv')
    search=pd.read_csv(directory/'inner_search.csv')
    calculated=validate_outputs(p,saved,search,folds,targets)
    summary=calculated.groupby('model')[METRICS].agg(['mean','std','count'])
    summary.columns=[f'{m}_{s}' for m,s in summary.columns]
    original=pd.read_csv(directory/'model_summary.csv',index_col='model').reindex(summary.index)
    check_close(summary,original[summary.columns],'summary')
    print(f'Validated {len(p):,} predictions, {len(saved)} model-fold metrics, {len(search)} inner search rows.',flush=True)
    intervals=[]
    for model,g in p.groupby('model'):
        intervals.append(group_intervals(g))
        print(f'Completed 2,000 group bootstrap draws: {model}',flush=True)
    ci=pd.concat(intervals,ignore_index=True)
    ci['estimate']=[summary.loc[row.model,row.metric+'_mean'] for row in ci.itertuples()]
    ci.to_csv(ci_path,index=False,lineterminator='\n')
    record=dict(status='scenario_A_full_cv_validated',source_feature_commit=m2['feature_commit'],
        m2_manifest_sha256=sha256(args.m2_manifest),m2_input_verification=modes,
        n_predictions=len(p),n_model_folds=len(saved),n_inner_search_rows=len(search),n_features=features.shape[1],
        bootstrap='2000 percentile draws, seed 42, fixed predictions, source groups jointly across repeats, equal fold means',
        budget_policy='integer percent; floor(N*p/100), minimum one; descending score, ascending numeric sequence_id; no positives -> recall NaN, precision 0',
        decision_basis='Team continuation of Scenario A; no instructor approval recorded',
        hashes={name:sha256(directory/name) for name in ('predictions.csv.gz','fold_metrics.csv','inner_search.csv','model_summary.csv','run.json','model_confidence_intervals.csv')},
        implementation_sha256={name:sha256(Path(__file__).with_name(name)) for name in ('mine_model_evaluation.py','budget_metrics.py','group_bootstrap.py','evaluation_metrics.py')},
        **versions())
    validation_path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(ci.to_string(index=False))


if __name__=='__main__':
    main()
