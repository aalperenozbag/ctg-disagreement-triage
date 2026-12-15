"""Independent Stage 6 validation and paired CIs on saved outer predictions."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

if __package__:
    from .split_data import DEFAULT_PATH, FOLDS_PATH, KEYS, ROOT, validate_folds
    from .train import SCORES, align_by_sequence, select_signal_features
    from .evaluation_metrics import score_predictions
    from .group_bootstrap import paired_group_bootstrap
else:
    from split_data import DEFAULT_PATH, FOLDS_PATH, KEYS, ROOT, validate_folds
    from train import SCORES, align_by_sequence, select_signal_features
    from evaluation_metrics import score_predictions
    from group_bootstrap import paired_group_bootstrap

MODELS = ('K0', 'K1', 'K2', 'K3', 'M1')
FOLD_KEY = ['repeat', 'outer_fold']
TEST_KEY = [*KEYS, *FOLD_KEY, 'seed']
METRICS = ['mae', 'rmse', 'spearman', 'pr_auc_ap']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add_input_arguments(parser):
    parser.add_argument('--workbook', type=Path, default=DEFAULT_PATH)
    parser.add_argument('--folds', type=Path, default=FOLDS_PATH)
    parser.add_argument('--targets', type=Path, default=ROOT/'results'/'targets.csv')
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'config'/'feasibility.json')


def input_hashes(args):
    return {name: sha256(getattr(args, name)) for name in ('workbook','folds','targets','features','config')}


def verify_input_hashes(args, expected):
    """Accept only exact bytes or a provably identical LF/CRLF text variant."""
    actual = input_hashes(args)
    modes = {}
    if set(actual) != set(expected):
        raise ValueError('Manifest input keys differ')
    for name, digest in actual.items():
        if digest == expected[name]:
            modes[name] = 'exact'
            continue
        if name == 'workbook':
            raise ValueError('Workbook checksum mismatch')
        data = getattr(args, name).read_bytes().replace(b'\r\n', b'\n')
        variants = {'LF': data, 'CRLF': data.replace(b'\n', b'\r\n')}
        match = [mode for mode, value in variants.items()
                 if hashlib.sha256(value).hexdigest() == expected[name]]
        if not match:
            raise ValueError(f'{name}: input checksum mismatch')
        modes[name] = 'line-ending-only: ' + match[0]
    return actual, modes


def versions():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)


def load_shared_inputs(args):
    """Verify source scores, shared folds and exact reviewed feature schema."""
    source = pd.read_excel(args.workbook, usecols=KEYS+SCORES+['doctoravg','fhr','ua','afm'])
    if (len(source), source[KEYS[1]].nunique()) != (3701,1357) or source[KEYS].isna().any().any() or source.sequence_id.duplicated().any():
        raise ValueError('Invalid CTG workbook IDs or size')
    if source.groupby(['fhr','ua','afm'], dropna=False).source_record_group.nunique().gt(1).any():
        raise ValueError('Identical raw signal triplets span source groups')
    folds = pd.read_csv(args.folds, dtype={'inner_fold':'Int64'})
    validate_folds(folds, source)
    targets = align_by_sequence(source, pd.read_csv(args.targets))
    if KEYS[1] not in targets or targets[KEYS[1]].isna().any():
        raise ValueError('Target table must include source group IDs')
    scores = source[SCORES].to_numpy(float)
    if not np.isfinite(scores).all() or np.any((scores<0)|(scores>100)):
        raise ValueError('Invalid expert scores')
    expected = np.column_stack([scores, scores.mean(axis=1), scores.std(axis=1,ddof=1)])
    if not np.allclose(targets[SCORES+['doctoravg','D_SD']], expected, atol=1e-8, rtol=0) or not np.allclose(source.doctoravg,expected[:,3],atol=1e-8,rtol=0):
        raise ValueError('Target table does not match original scores')
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if config['high_quantile'] != .8:
        raise ValueError('Expected the agreed 80th-percentile threshold')
    columns, quality = config['feature_columns'],config['quality_columns']
    if not quality or len(set(quality))!=len(quality) or not set(quality)<=set(columns):
        raise ValueError('Invalid quality allowlist')
    features = select_signal_features(align_by_sequence(source,pd.read_csv(args.features)),columns)
    if any(any(w in c.lower() for w in ('doctor','target','disagreement','benchmark','sequence_id','source_record_group')) for c in features):
        raise ValueError('Suspicious signal feature name')
    grouped = features.join(source.set_index('sequence_id')[[KEYS[1]]])
    if grouped.groupby(list(features.columns), dropna=False)[KEYS[1]].nunique().gt(1).any():
        raise ValueError('Identical feature vectors span source groups')
    return folds, targets.set_index('sequence_id'), features


def expected_test_rows(folds, targets):
    """Rebuild held-out labels with cutoffs learned in each outer training fold."""
    rows = []
    for _, fold in folds.groupby(FOLD_KEY):
        train = fold[fold.outer_role.eq('train')]
        test = fold[fold.outer_role.eq('test')]
        cutoff = targets.loc[train.sequence_id,'D_SD'].quantile(.8)
        truth = targets.loc[test.sequence_id,'D_SD'].to_numpy(float)
        rows.append(test[TEST_KEY].assign(y_true=truth,D_high=(truth>=cutoff).astype(int)))
    return pd.concat(rows,ignore_index=True)


def validate_predictions(predictions, expected):
    required = TEST_KEY+['scenario','reader','target','model','y_true','D_high','y_pred','y_score']
    if not set(required)<=set(predictions) or predictions.columns.duplicated().any():
        raise ValueError('Prediction schema mismatch')
    p = predictions.copy()
    p['reader'] = p.reader.fillna('').astype(str)
    if p[required].isna().any().any() or set(p.model)!=set(MODELS) or set(p.scenario)!={'A'} or set(p.target)!={'D_SD'} or set(p.reader)!={''}:
        raise ValueError('Unexpected prediction data, models or scenario')
    if not np.isfinite(p[['y_true','y_pred','y_score','D_high']].to_numpy(float)).all() or not np.array_equal(p.y_pred,p.y_score):
        raise ValueError('Invalid regression predictions or ranking scores')
    for name, group in p.groupby('model'):
        match=expected.merge(group,on=TEST_KEY,how='outer',validate='one_to_one',suffixes=('_expected','_actual'),indicator=True)
        if not match['_merge'].eq('both').all() or not np.allclose(match.y_true_expected,match.y_true_actual,atol=1e-8,rtol=0) or not match.D_high_expected.eq(match.D_high_actual).all():
            raise ValueError(f'{name}: held-out keys, truth or labels differ')
    return p


def compute_fold_metrics(p):
    return pd.DataFrame([dict(model=name,repeat=r,outer_fold=f,test_size=len(g),**score_predictions(g.y_true,g.D_high,g.y_pred,y_score=g.y_score)) for (name,r,f),g in p.groupby(['model',*FOLD_KEY])])


def verify_saved_metrics(calculated,saved):
    keys=['model',*FOLD_KEY]
    joined=calculated.merge(saved[keys+['test_size',*METRICS]],on=keys,how='outer',suffixes=('_ours','_saved'),indicator=True,validate='one_to_one')
    if not joined['_merge'].eq('both').all():
        raise ValueError('Saved metric keys differ')
    for name in ['test_size',*METRICS]:
        if not np.allclose(joined[name+'_ours'],joined[name+'_saved'],atol=1e-10,rtol=1e-10,equal_nan=True):
            raise ValueError(f'Saved {name} differs from recomputed metrics')


def decision(comparison):
    rows=comparison.set_index('metric')
    mae,ap=rows.loc['mae'],rows.loc['pr_auc_ap']
    available=bool(mae.ci_available and ap.ci_available)
    passed=bool(available and mae.difference<0 and mae.difference_ci_high<0 and ap.difference>0 and ap.difference_ci_low>0)
    return dict(required_intervals_available=available,statistical_rule_pass=passed,ap_gain_at_least_0_05=bool(ap.difference>=.05),supervisor_approval=False,interpretation='Statistical continuation criterion met for these predictions.' if passed else 'Criterion not established; consult supervisor.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument('--feasibility-dir',type=Path,default=ROOT/'results'/'stage-6')
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'2026-12-15'/'mine-feasibility')
    args=parser.parse_args()
    if args.output.resolve()==args.feasibility_dir.resolve():
        parser.error('Use a separate output directory')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new output directory; never overwrite an earlier run')
    manifest_path=args.feasibility_dir/'run.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    hashes, hash_modes = verify_input_hashes(args, manifest['hashes'])
    if not isinstance(manifest.get('full_grid'),bool):
        raise ValueError('Input checksums or run status do not match; use original run inputs')
    folds,targets,features=load_shared_inputs(args)
    pred_path=args.feasibility_dir/'predictions.csv.gz'
    saved_path=args.feasibility_dir/'fold_metrics.csv'
    p=validate_predictions(pd.read_csv(pred_path),expected_test_rows(folds,targets))
    metrics=compute_fold_metrics(p)
    verify_saved_metrics(metrics,pd.read_csv(saved_path))
    summary=metrics.groupby('model')[METRICS].agg(['mean','std','count']).reindex(MODELS)
    summary.columns=[f'{metric}_{stat}' for metric,stat in summary.columns]
    print(f'Validated {len(p):,} predictions, {len(metrics)} model-fold metrics, {features.shape[1]} features.',flush=True)
    comparison,draws=paired_group_bootstrap(p[p.model.eq('K2')],p[p.model.eq('M1')],n_boot=2000,seed=42,metrics=('mae','pr_auc_ap'))
    result=decision(comparison)
    result.update(dict(status='full_grid_recorded_pending_review' if manifest['full_grid'] else 'preliminary_pilot',feature_commit=manifest.get('feature_commit'),full_grid=manifest['full_grid'],n_segments=len(targets),n_groups=int(targets[KEYS[1]].nunique()),n_predictions=len(p),n_outer_folds=15,n_features=features.shape[1],cross_group_identical_raw_triplets=0,cross_group_identical_feature_vectors=0,input_hashes=hashes,original_run_hashes=manifest['hashes'],hash_verification=hash_modes,prediction_sha256=sha256(pred_path),fold_metrics_sha256=sha256(saved_path),source_manifest_sha256=sha256(manifest_path),implementation_sha256={name:sha256(Path(__file__).with_name(name)) for name in ('mine_feasibility.py','group_bootstrap.py','evaluation_metrics.py')},**versions(),bootstrap='2000 percentile draws, seed 42; paired group counts across repeats, equal outer-fold means; fixed predictions, no refitting',limitations='Feature provenance, common environment, full-grid status, Ceyda quality interpretation and supervisor decision remain to be reviewed before M2 closure. Not clinical validation.'))
    mae, ap = comparison.set_index('metric').loc[['mae','pr_auc_ap']].itertuples()
    result['decision_note'] = (
        f'M1 versus K2: MAE difference {mae.difference:.6f} '
        f'(95% CI {mae.difference_ci_low:.6f} to {mae.difference_ci_high:.6f}); '
        f'AP difference {ap.difference:.6f} '
        f'(95% CI {ap.difference_ci_low:.6f} to {ap.difference_ci_high:.6f}). '
        + result['interpretation'] + ' This result is ' + result['status'] +
        '; Ceyda’s K1/M1 quality interpretation and supervisor review remain required.'
    )
    args.output.mkdir(parents=True,exist_ok=True)
    summary.to_csv(args.output/'model_summary.csv',lineterminator='\n')
    comparison.to_csv(args.output/'paired_comparison.csv',index=False,lineterminator='\n')
    draws.to_csv(args.output/'bootstrap_draws.csv.gz',index=False,lineterminator='\n',compression={'method':'gzip','mtime':0})
    (args.output/'run.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(summary.to_string())
    print(comparison[['metric','baseline','candidate','difference','difference_ci_low','difference_ci_high','n_valid']].to_string(index=False))
    print(result['status'],result['interpretation'])


if __name__=='__main__':
    main()
