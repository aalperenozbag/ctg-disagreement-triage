"""Stage 9 preparation: fold-local adjusted targets and sensitivity thresholds.

These are target diagnostics, not a trained H4 or sensitivity experiment.
Call prepare_split separately for each inner and outer training partition.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .train import SCORES
from .mine_feasibility import (add_input_arguments, load_shared_inputs, sha256,
                               verify_input_hashes, versions)
from .split_data import ROOT

QUANTILES = (.7, .8, .9)


def prepare_split(train, evaluate):
    """Fit doctor biases and target thresholds without seeing evaluation scores."""
    if (train.empty or evaluate.empty or not train.index.is_unique or not evaluate.index.is_unique
            or not set(train.index).isdisjoint(evaluate.index)
            or not set(train.source_record_group).isdisjoint(evaluate.source_record_group)
            or train.source_record_group.isna().any() or evaluate.source_record_group.isna().any()):
        raise ValueError('Invalid group split')
    tr, te = train[SCORES], evaluate[SCORES]
    for scores in (tr, te):
        if not np.isfinite(scores).all().all() or not ((scores >= 0) & (scores <= 100)).all().all():
            raise ValueError('Invalid doctor scores')
    bias = tr.sub(tr.mean(axis=1), axis=0).mean(axis=0)

    def targets(scores, source):
        result = pd.DataFrame({'D_SD': scores.std(axis=1, ddof=1),
                               'D_range': scores.max(axis=1)-scores.min(axis=1),
                               'D_adj': scores.sub(bias, axis=1).std(axis=1, ddof=1)})
        # Preserve the canonical CSV values after checking them against the scores.
        # Recomputing a mathematically equal value may move a threshold tie by one ULP.
        for name in ('D_SD', 'D_range'):
            if name in source:
                np.testing.assert_allclose(source[name], result[name], atol=1e-8, rtol=0)
                result[name] = source[name]
        return result

    a, b = targets(tr, train), targets(te, evaluate)
    thresholds = {name: {q: float(a[name].quantile(q)) for q in QUANTILES} for name in a}
    for name, cuts in thresholds.items():
        for q, cut in cuts.items():
            label = f'{name}_high_{round((1-q)*100)}'
            a[label] = a[name].ge(cut).astype(int)
            b[label] = b[name].ge(cut).astype(int)
    return a, b, bias, thresholds


def diagnostics(folds, targets):
    rows = []
    for (repeat, outer), split in folds.groupby(['repeat','outer_fold']):
        train = split[split.outer_role.eq('train')].set_index('sequence_id')
        test = split[split.outer_role.eq('test')].set_index('sequence_id')
        partitions = [(0, train.index, test.index)]
        partitions += [(i, train.index[train.inner_fold.ne(i)], train.index[train.inner_fold.eq(i)])
                       for i in (1,2,3)]
        for inner, tr, te in partitions:
            a,b,bias,cuts = prepare_split(targets.loc[tr], targets.loc[te])
            for target, thresholds in cuts.items():
                for q, cut in thresholds.items():
                    rows.append(dict(repeat=repeat, outer_fold=outer, inner_fold=inner,
                        target=target, quantile=q, cutoff=cut, train_size=len(a), eval_size=len(b),
                        train_positive=int(a[target].ge(cut).sum()), eval_positive=int(b[target].ge(cut).sum()),
                        train_mean=a[target].mean(), eval_mean=b[target].mean(),
                        **{f'bias_{d}':bias[d] for d in SCORES}))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.output.with_suffix('.run.json')
    if args.output.exists() or manifest_path.exists():
        parser.error('Choose a new output file')
    baseline = json.loads((ROOT/'results/stage-6-full-grid/run.json').read_text())
    hashes, modes = verify_input_hashes(args, baseline['hashes'])
    folds, targets, _ = load_shared_inputs(args)
    result = diagnostics(folds, targets)
    if len(result) != 540:
        raise ValueError('Expected 15 outer and 45 inner partitions, 9 rows each')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output,index=False)
    manifest = dict(status='target_preparation_only', n_outer_folds=15, n_inner_folds=45,
                    n_diagnostics=len(result), quantiles=QUANTILES, ties='positive',
                    bias='mean(d_j - row_mean), fitted on each training partition',
                    input_hashes=hashes, checksum_modes=modes,
                    implementation_sha256=sha256(__file__),
                    output_sha256=sha256(args.output), **versions())
    manifest_path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    outer = result[(result.inner_fold == 0) & (result['quantile'] == .8)]
    print('Prepared', len(result), 'target diagnostics (no model fitting)')
    print(outer.groupby('target')[['train_mean','eval_mean']].mean().to_string())


if __name__ == '__main__':
    main()
