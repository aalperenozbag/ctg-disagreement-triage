"""Scenario A linear baselines and rater-specific Ridge heads (Stage 7).

Turn 2 prepares these models; use --pilot for a fixed one-fold smoke run.
Run all 15 outer folds only after the M2 decision, with --run-all.
All hyperparameter selection and preprocessing are restricted to training.
"""
import argparse
import json
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

if __package__:
    from .train import SCORES, PREDICTION_COLUMNS
    from .split_data import ROOT
    from .evaluation_metrics import calculate_mae, calculate_pr_auc, score_predictions
    from .mine_feasibility import add_input_arguments, input_hashes, load_shared_inputs, sha256, versions
else:
    from train import SCORES, PREDICTION_COLUMNS
    from split_data import ROOT
    from evaluation_metrics import calculate_mae, calculate_pr_auc, score_predictions
    from mine_feasibility import add_input_arguments, input_hashes, load_shared_inputs, sha256, versions

ALPHAS = (0.01, 0.1, 1.0, 10.0)
HIGH_QUANTILE = 0.8
MODELS = ('Ridge', 'Logistic', 'Ridge_Raters')


def make_pipeline_for(kind, alpha, seed):
    """Mirror train.py's fold-local median imputation and standardization.

    Ridge minimizes SSE + alpha*||w||^2. For the logistic model we choose
    summed binary log loss + alpha/2*||w||^2 (unweighted L2, free intercept),
    so scikit-learn C = 1/alpha. No sample-size-normalized penalty is assumed.
    """
    if alpha not in ALPHAS:
        raise ValueError('alpha must be in the pre-specified grid')
    if kind == 'ridge':
        estimator = Ridge(alpha=alpha, solver='svd')
    elif kind == 'logistic':
        estimator = LogisticRegression(C=1.0/alpha, solver='lbfgs', max_iter=3000,
                                       tol=1e-6, random_state=seed)
    else:
        raise ValueError(f'Unknown model kind: {kind}')
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                         StandardScaler(), estimator)


def high_labels(train_target, eval_target):
    """Learn the threshold only from the given training partition; include ties."""
    train = np.asarray(train_target, dtype=float)
    evaluate = np.asarray(eval_target, dtype=float)
    if (train.ndim != 1 or evaluate.ndim != 1 or not train.size or not evaluate.size
            or not np.isfinite(train).all() or not np.isfinite(evaluate).all()
            or np.any(train < 0) or np.any(evaluate < 0)):
        raise ValueError('Targets must be finite')
    cutoff = float(np.quantile(train, HIGH_QUANTILE))
    return (train >= cutoff).astype(int), (evaluate >= cutoff).astype(int), cutoff


def fit_model(kind, alpha, seed, features, target):
    if kind == 'logistic' and np.unique(target).size != 2:
        raise ValueError('Logistic training requires both classes')
    pipeline = make_pipeline_for(kind, alpha, seed)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        pipeline.fit(features, target)
    return pipeline


def predict_model(pipeline, kind, features):
    if kind == 'logistic':
        classes = pipeline.classes_
        positive = np.flatnonzero(classes == 1)
        if len(positive) != 1:
            raise ValueError('Positive class not present')
        result = pipeline.predict_proba(features)[:, positive[0]]
    else:
        result = pipeline.predict(features)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite model predictions')
    return result


def tune_alpha(kind, x, y, inner_folds, groups, seed):
    """Choose by equal inner-fold MAE (Ridge) or AP (logistic).

    Logistic cutoffs are recomputed inside EACH inner training subset, then
    applied unchanged to its validation subset. Never use outer test labels.
    Undefined validation AP invalidates that fold for model selection rather
    than replacing it with zero. Compare all settings on the same folds.
    """
    if not x.index.equals(y.index) or not x.index.equals(inner_folds.index) or not x.index.equals(groups.index):
        raise ValueError('Training rows are not aligned')
    if inner_folds.isna().any() or set(inner_folds) != {1,2,3} or groups.isna().any():
        raise ValueError('Expected three complete inner group folds')
    splits = []
    for inner in sorted(inner_folds.unique()):
        valid = inner_folds.eq(inner)
        if not set(groups[~valid]).isdisjoint(groups[valid]):
            raise ValueError('Inner group overlap')
        train_y, valid_y = y.loc[~valid], y.loc[valid]
        cutoff = np.nan
        if kind == 'logistic':
            train_y, valid_y, cutoff = high_labels(train_y, valid_y)
            if np.unique(train_y).size != 2:
                raise ValueError('Single-class inner training partition')
            if np.unique(valid_y).size != 2:
                raise ValueError('Undefined AP in inner validation; review fold design')
        splits.append((int(inner), x.loc[~valid], x.loc[valid], train_y, valid_y, cutoff))
    rows = []
    for alpha in ALPHAS:
        for inner, train_x, valid_x, train_y, valid_y, cutoff in splits:
            pipeline = fit_model(kind, alpha, seed, train_x, train_y)
            prediction = predict_model(pipeline, kind, valid_x)
            metric = calculate_pr_auc(valid_y, prediction) if kind == 'logistic' else calculate_mae(valid_y, prediction)
            if not np.isfinite(metric):
                raise ValueError('Undefined inner validation metric')
            rows.append(dict(alpha=alpha, inner_fold=inner, metric='pr_auc_ap' if kind=='logistic' else 'mae',
                             score=metric, inner_cutoff=cutoff))
    scores = pd.DataFrame(rows)
    means = scores.groupby('alpha').score.mean()
    # Grid is ascending; stable tie break picks the smallest alpha.
    best = float(means.idxmax() if kind == 'logistic' else means.idxmin())
    return best, scores.assign(selected=scores.alpha.eq(best))


def predict_raters(scores):
    """Calculate S5 from three model predictions, not three real test scores."""
    array = np.asarray(scores, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError('Three finite predicted scores per segment are required')
    return array.std(axis=1, ddof=1)


def run_outer_fold(fold, targets, features):
    """Fit three model approaches on one untouched outer split."""
    train = fold[fold.outer_role.eq('train')].set_index('sequence_id')
    test = fold[fold.outer_role.eq('test')].set_index('sequence_id')
    if not set(train.index).isdisjoint(test.index) or not set(train.source_record_group).isdisjoint(test.source_record_group):
        raise ValueError('Outer train/test overlap')
    if train.index.duplicated().any() or test.index.duplicated().any() or train.empty or test.empty:
        raise ValueError('Invalid outer fold coverage')
    if test.inner_fold.notna().any() or fold.seed.nunique()!=1:
        raise ValueError('Invalid outer test assignment or seed')
    seed = int(fold.seed.iloc[0])
    repeat, outer = int(fold.repeat.iloc[0]), int(fold.outer_fold.iloc[0])
    train_x, test_x = features.loc[train.index], features.loc[test.index]
    train_y, test_y = targets.loc[train.index], targets.loc[test.index]
    labels_train, labels_test, cutoff = high_labels(train_y.D_SD, test_y.D_SD)
    results, metrics, search = [], [], []
    for model in MODELS:
        start = perf_counter()
        settings = {}
        extra = {name: np.full(len(test), np.nan) for name in
                 ('probability', 'S5', *[f'predicted_{d}' for d in SCORES])}
        heads = SCORES if model == 'Ridge_Raters' else ['D_SD']
        kind = 'logistic' if model == 'Logistic' else 'ridge'
        predictions = []
        for head in heads:
            alpha, grid = tune_alpha(kind, train_x, train_y[head], train.inner_fold,
                                     train.source_record_group, seed)
            grid['model'] = model
            grid['head'] = head if kind=='ridge' else 'D_high'
            grid['repeat'], grid['outer_fold'], grid['seed'] = repeat,outer,seed
            search.append(grid)
            settings[head if kind=='ridge' else 'D_high'] = dict(alpha=alpha, **({'C':1/alpha} if kind=='logistic' else {}))
            label = labels_train if kind=='logistic' else train_y[head]
            pipeline = fit_model(kind, alpha, seed, train_x, label)
            predictions.append(predict_model(pipeline, kind, test_x))
        if model == 'Ridge_Raters':
            rater_scores = np.column_stack(predictions)
            prediction = predict_raters(rater_scores)
            extra.update({f'predicted_{doctor}': rater_scores[:,i] for i,doctor in enumerate(SCORES)})
            extra['S5'] = prediction
        else:
            prediction = predictions[0]
        if kind=='logistic':
            truth, target = labels_test, 'D_high'
            # y_pred/y_score are probabilities, not a continuous D_SD prediction.
            values = dict(mae=np.nan,rmse=np.nan,spearman=np.nan,
                          pr_auc_ap=calculate_pr_auc(labels_test,prediction),
                          brier=brier_score_loss(labels_test,prediction))
            extra['probability'] = prediction
        else:
            truth, target = test_y.D_SD.to_numpy(), 'D_SD'
            values = dict(**score_predictions(truth,labels_test,prediction), brier=np.nan)
        results.append(test.reset_index().assign(scenario='A',reader='',model=model,
            y_true=truth,y_pred=prediction,D_high=labels_test,y_score=prediction,target=target,
            **extra))
        metrics.append(dict(model=model,scenario='A',reader='',target=target,repeat=repeat,outer_fold=outer,
                            seed=seed,train_size=len(train),test_size=len(test),cutoff=cutoff,
                            settings=json.dumps(settings,sort_keys=True),fit_predict_seconds=perf_counter()-start,
                            **values))
    columns = [*PREDICTION_COLUMNS,'y_score','target','seed','probability',
               *[f'predicted_{d}' for d in SCORES],'S5']
    return pd.concat(results,ignore_index=True).reindex(columns=columns),pd.DataFrame(metrics),pd.concat(search,ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--pilot',action='store_true',help='Fixed repeat 1 / outer fold 1 integration test')
    mode.add_argument('--run-all',action='store_true',help='All 15 folds, only after M2 approval')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    output = args.output or ROOT/'results'/'2026-12-15'/('mine-linear-pilot' if args.pilot else 'mine-linear-models')
    if output.exists() and any(output.iterdir()):
        parser.error('Use a new output directory; never overwrite an earlier run')
    folds, targets, features = load_shared_inputs(args)
    partitions = list(folds.groupby(['repeat','outer_fold'],sort=True))
    if args.pilot:
        partitions = [((r,f),fold) for (r,f),fold in partitions if (r,f)==(1,1)]
    predictions, metrics, search = [], [], []
    for (repeat,outer),fold in partitions:
        p,m,s = run_outer_fold(fold,targets,features)
        predictions.append(p)
        metrics.append(m)
        search.append(s)
        print(f'Completed repeat {repeat}, outer fold {outer}',flush=True)
    predictions = pd.concat(predictions,ignore_index=True)
    metrics = pd.concat(metrics,ignore_index=True)
    search = pd.concat(search,ignore_index=True)
    output.mkdir(parents=True,exist_ok=True)
    predictions.to_csv(output/'predictions.csv.gz',index=False,lineterminator='\n',compression={'method':'gzip','mtime':0})
    metrics.to_csv(output/'fold_metrics.csv',index=False,lineterminator='\n')
    search.to_csv(output/'inner_search.csv',index=False,lineterminator='\n')
    summary = metrics.groupby('model')[['mae','rmse','spearman','pr_auc_ap','brier']].agg(['mean','std','count'])
    summary.columns = [f'{metric}_{stat}' for metric,stat in summary.columns]
    summary.to_csv(output/'model_summary.csv',lineterminator='\n')
    run = dict(status='turn2_single_fold_pilot' if args.pilot else 'all_outer_folds',
               n_outer_folds=len(partitions), n_predictions=len(predictions), alpha_grid=ALPHAS,
               logistic_penalty='summed log loss + alpha/2 * squared L2 norm, C=1/alpha',
               selection='inner MAE for ridge heads; inner AP for logistic; smallest alpha on ties',
               thresholds='80th percentile of D_SD from respective inner or outer training data; ties positive',
               input_hashes=input_hashes(args),implementation_sha256={name:sha256(Path(__file__).with_name(name)) for name in ('mine_linear_models.py','mine_feasibility.py','evaluation_metrics.py','train.py')},**versions())
    (output/'run.json').write_text(json.dumps(run,indent=2)+'\n',encoding='utf-8')
    print(metrics[['model','repeat','outer_fold','mae','rmse','spearman','pr_auc_ap','brier']].to_string(index=False))


if __name__ == '__main__':
    main()
