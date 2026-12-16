"""Scenario B linear models, three first-reader rotations (Stage 7)."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .mine_linear_models import ALPHAS, MODELS, fit_model, high_labels, predict_model, tune_alpha
from .mine_feasibility import add_input_arguments, load_shared_inputs, sha256, versions, verify_input_hashes
from .evaluation_metrics import calculate_pr_auc, score_predictions
from .stage7_xgb import rotation
from .stage7_table import FOLD, reference, validate, summarize, intervals
from .train import SCORES, PREDICTION_COLUMNS
from .split_data import ROOT

METRICS = ['mae', 'rmse', 'spearman', 'pr_auc_ap', 'brier']
BASE_COMMIT = '1c84dcda5e3f9c9c1bb6b47620836024fd813690'


def metrics_for(model, truth, high, prediction):
    if model == 'Logistic':
        return dict(mae=np.nan, rmse=np.nan, spearman=np.nan,
                    pr_auc_ap=calculate_pr_auc(high, prediction), brier=brier_score_loss(high, prediction))
    return dict(**score_predictions(truth, high, prediction), brier=np.nan)


def run_rotation_fold(fold, targets, features, reader):
    """Only the first reader's actual score is visible at prediction time."""
    x, target, truth = rotation(features, targets, reader)
    np.testing.assert_allclose(truth, targets.loc[x.index, target], atol=1e-10, rtol=0)
    # Use the shared CSV representation for exact threshold ties.
    truth = targets.loc[x.index, target]
    train = fold[fold.outer_role.eq('train')].set_index('sequence_id')
    test = fold[fold.outer_role.eq('test')].set_index('sequence_id')
    if (train.empty or test.empty or not train.index.is_unique or not test.index.is_unique
            or not set(train.index).isdisjoint(test.index)
            or not set(train.source_record_group).isdisjoint(test.source_record_group)
            or test.inner_fold.notna().any() or fold.seed.nunique() != 1):
        raise ValueError('Invalid outer split')
    tr, te = x.loc[train.index], x.loc[test.index]
    y, actual = truth.loc[train.index], truth.loc[test.index]
    labels, high, cutoff = high_labels(y, actual)
    repeat, outer, seed = (int(fold[c].iloc[0]) for c in ('repeat', 'outer_fold', 'seed'))
    others = [d for d in SCORES if d != reader]
    predictions, metrics, search = [], [], []
    for model in MODELS:
        start = perf_counter()
        kind = 'logistic' if model == 'Logistic' else 'ridge'
        heads = others if model == 'Ridge_Raters' else [target]
        settings, scores = {}, {}
        extra = dict(probability=np.nan, S5=np.nan, **{f'predicted_{d}': np.nan for d in SCORES})
        for head in heads:
            train_y = targets.loc[train.index, head] if head in others else y
            alpha, grid = tune_alpha(kind, tr, train_y, train.inner_fold, train.source_record_group, seed)
            name = 'D_high' if kind == 'logistic' else head
            search.append(grid.assign(reader=reader, scenario='B', model=model, head=name,
                                      repeat=repeat, outer_fold=outer, seed=seed))
            settings[name] = {'alpha': alpha, **({'C': 1/alpha} if kind == 'logistic' else {})}
            pipe = fit_model(kind, alpha, seed, tr, labels if kind == 'logistic' else train_y)
            scores[head] = predict_model(pipe, kind, te)
        if model == 'Ridge_Raters':
            pred = np.mean([np.abs(scores[d] - te[reader].to_numpy()) for d in others], axis=0)
            extra.update({f'predicted_{d}': scores[d] for d in others})
            extra['S5'] = pred
        else:
            pred = scores[target]
        outcome, name = (high, 'D_high') if model == 'Logistic' else (actual.to_numpy(), target)
        if model == 'Logistic':
            extra['probability'] = pred
        meta = dict(scenario='B', reader=reader, model=model, target=name,
                    repeat=repeat, outer_fold=outer, seed=seed)
        predictions.append(test.reset_index().assign(**meta, y_true=outcome, y_pred=pred,
                           D_high=high, y_score=pred, **extra))
        metrics.append(dict(**meta, cutoff=cutoff, train_size=len(train), test_size=len(test),
                            settings=json.dumps(settings, sort_keys=True),
                            fit_predict_seconds=perf_counter()-start, **metrics_for(model,outcome,high,pred)))
    columns = [*PREDICTION_COLUMNS, 'y_score', 'target', 'seed', 'probability',
               *[f'predicted_{d}' for d in SCORES], 'S5']
    return (pd.concat(predictions, ignore_index=True)[columns], pd.DataFrame(metrics),
            pd.concat(search, ignore_index=True))


def validate_rotation(p, m, s, folds, targets, reader):
    expected = reference(folds, targets.reset_index(), reader)
    if set(p.model) != set(MODELS) or len(m) != 45 or len(s) != 720:
        raise ValueError('Incomplete rotation')
    if (m.duplicated(['model', *FOLD]).any() or set(m.reader) != {reader}
            or set(s.reader) != {reader} or set(m.scenario) != {'B'} or set(s.scenario) != {'B'}
            or set(m.model) != set(MODELS) or set(s.model) != set(MODELS)):
        raise ValueError('Invalid fold metrics')
    parts = {}
    for model, part in p.groupby('model'):
        part = validate(part, expected, reader)
        np.testing.assert_allclose(part.y_score, part.y_pred, atol=1e-10)
        if model == 'Logistic':
            np.testing.assert_allclose(part.probability, part.y_pred)
        if model == 'Ridge_Raters':
            cols = [f'predicted_{d}' for d in SCORES if d != reader]
            first = part.sequence_id.map(targets[reader])
            if not np.isfinite(part[cols]).all().all() or part[f'predicted_{reader}'].notna().any():
                raise ValueError('Invalid predicted reader scores')
            np.testing.assert_allclose(part[cols].sub(first, axis=0).abs().mean(axis=1), part.S5)
            np.testing.assert_allclose(part.S5, part.y_pred)
        for key, chunk in part.groupby(FOLD):
            row = m[(m.model == model) & (m.repeat == key[0]) & (m.outer_fold == key[1])].iloc[0]
            split = folds[(folds.repeat == key[0]) & (folds.outer_fold == key[1])]
            train = split[split.outer_role == 'train'].set_index('sequence_id')
            y = targets.loc[train.index, f'D_B_{reader}']
            if (row.train_size != len(train) or row.test_size != len(chunk)
                    or row.seed != chunk.seed.iloc[0] or row.target != chunk.target.iloc[0]
                    or not np.isfinite(row.fit_predict_seconds) or row.fit_predict_seconds < 0):
                raise ValueError('Invalid fold metadata')
            np.testing.assert_allclose(row.cutoff, y.quantile(.8), atol=1e-10, rtol=0)
            values = metrics_for(model,chunk.y_true,chunk.D_high,chunk.y_pred)
            np.testing.assert_allclose([row[k] for k in METRICS], [values[k] for k in METRICS], equal_nan=True, atol=1e-9)
            grid = s[(s.model == model) & (s.repeat == key[0]) & (s.outer_fold == key[1])]
            settings = json.loads(row.settings)
            if set(grid['head']) != set(settings):
                raise ValueError('Search heads mismatch')
            for head, g in grid.groupby('head'):
                if not np.isfinite(g.score).all() or not g.seed.eq(row.seed).all():
                    raise ValueError('Invalid search metadata')
                if len(g) != 12 or set(zip(g.alpha, g.inner_fold)) != {(a,i) for a in ALPHAS for i in (1,2,3)}:
                    raise ValueError('Incomplete inner search')
                means = g.groupby('alpha').score.mean()
                best = means.idxmax() if model == 'Logistic' else means.idxmin()
                if best != settings[head]['alpha'] or not g.selected.eq(g.alpha.eq(best)).all():
                    raise ValueError('Wrong selected alpha')
                if model == 'Logistic':
                    cuts = {i: y[train.inner_fold.ne(i)].quantile(.8) for i in (1,2,3)}
                    np.testing.assert_allclose(g.inner_cutoff, g.inner_fold.map(cuts), atol=1e-10)
        parts[model] = part
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    baseline = json.loads((ROOT/'results/stage-6-full-grid/run.json').read_text())
    hashes, modes = verify_input_hashes(args, baseline['hashes'])
    folds, targets, features = load_shared_inputs(args)
    args.output.mkdir(parents=True)
    tables, pooled = [], {}
    for reader in SCORES:
        blocks = [[], [], []]
        for key, fold in folds.groupby(FOLD):
            for block, result in zip(blocks, run_rotation_fold(fold, targets, features, reader)):
                block.append(result)
            print(reader, key, 'complete', flush=True)
        p, m, s = [pd.concat(block, ignore_index=True) for block in blocks]
        parts = validate_rotation(p, m, s, folds, targets, reader)
        out = args.output/f'B-{reader}'
        out.mkdir()
        p.to_csv(out/'predictions.csv.gz', index=False, compression={'method':'gzip','mtime':0})
        m.to_csv(out/'fold_metrics.csv', index=False)
        s.to_csv(out/'inner_search.csv', index=False)
        # Validate the serialized handoff, preserving exact floating-point ties.
        p = pd.read_csv(out/'predictions.csv.gz', float_precision='round_trip')
        m = pd.read_csv(out/'fold_metrics.csv', float_precision='round_trip')
        s = pd.read_csv(out/'inner_search.csv', float_precision='round_trip')
        parts = validate_rotation(p, m, s, folds, targets, reader)
        for model, part in parts.items():
            scores, boot = summarize(part, draws=2000)
            brier = m[m.model.eq(model)].sort_values(FOLD).brier.to_numpy()
            scores['brier'] = brier
            tables.append(dict(reader=reader, model=model, folds=15, **intervals(scores,boot),
                               brier_mean=np.mean(brier), brier_sd=np.std(brier,ddof=1)))
            pooled.setdefault(model, []).append((scores,boot))
    for model, values in pooled.items():
        scores = pd.concat([v[0] for v in values]).groupby(FOLD).mean().reset_index()
        boot = np.mean([v[1] for v in values],axis=0)
        tables.append(dict(reader='reader_mean',model=model,folds=15,**intervals(scores,boot),
                           brier_mean=scores.brier.mean(),brier_sd=scores.brier.std()))
    summary = pd.DataFrame(tables)
    summary.to_csv(args.output/'model_summary.csv',index=False)
    manifest = dict(status='complete',base_commit=BASE_COMMIT,scenario='B',readers=SCORES,n_outer_folds=15,
                    n_predictions=99927,n_fold_metrics=135,n_inner_search=2160,alpha_grid=ALPHAS,
                    serialized_predictions_validated=True,
                    integration_handoff='B-doctor1/2/3/predictions.csv.gz; official Mine submission',
                    threshold='reader-specific training D_B quantile .8; ties positive',
                    s5='mean absolute deviation of two predicted scores from known reader',
                    bootstrap='2000 common source-group draws, seed 42; reader means within fold and draw',
                    input_hashes=hashes,checksum_modes=modes,
                    implementation_sha256={n:sha256(Path(__file__).with_name(n)) for n in
                    ('mine_scenario_b.py','mine_linear_models.py','stage7_table.py','stage7_xgb.py','evaluation_metrics.py')},**versions())
    (args.output/'run.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(summary[['reader','model','mae_mean','pr_auc_ap_mean','brier_mean']].to_string(index=False))


if __name__ == '__main__':
    main()
