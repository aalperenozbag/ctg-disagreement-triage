"""Verify the 17 December SHAP, calibration and A/B budget handoffs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .stage7_figures import explain
from .stage7_report import REPORT, collect
from .stage7_table import MATCH, reference
from .stage7_xgb import (FOLD, OUT, ROOT, SCORES, TARGETS_PATH, load_modeling_inputs,
                         rotation, verify_input_hashes)
from .turn5_reconcile import OUT as BUDGET, reconcile, render

DEST = ROOT / "results/2026-12-17/alperen-validation"


def calibration_stats(p):
    if not p.probability.between(0, 1).all() or not p.D_high.isin([0, 1]).all():
        raise ValueError("Invalid event or probability")
    error = (p.probability - p.D_high).pow(2)
    fold = p.assign(brier=error).groupby(FOLD).brier.mean()
    bins = np.searchsorted(np.linspace(0, 1, 11)[1:], p.probability, side="left")
    curve = p.groupby(bins).agg(n=("D_high", "size"), predicted=("probability", "mean"),
                                observed=("D_high", "mean"))
    curve.index.name = "bin"
    return fold, curve, error.mean()


def check_rotation(reader, signals, folds, targets, checkpoints):
    label = f"B-{reader}" if reader else "A"
    folder = REPORT / label
    expected = reference(folds, targets, reader)
    models, _, _ = collect(OUT, None, reader, expected, folds, targets)
    p = models["Logistic"]
    saved = pd.read_csv(folder / "probability.csv.gz", float_precision="round_trip")
    if not saved.source.eq("team").all() or len(p) != 11103:
        raise ValueError(f"Incomplete probability handoff for {label}")
    columns = MATCH + ["D_high", "probability"]
    pd.testing.assert_frame_equal(p[columns].reset_index(drop=True), saved[columns],
                                  check_dtype=False, check_exact=True)
    fold, curve, pooled = calibration_stats(p)
    pd.testing.assert_frame_equal(fold.reset_index(), pd.read_csv(folder / "brier.csv"))
    pd.testing.assert_frame_equal(curve.reset_index(), pd.read_csv(folder / "reliability.csv"))
    shap = pd.read_csv(folder / "shap.csv")
    if checkpoints:
        features = rotation(signals, targets.set_index("sequence_id"), reader)[0]
        with TemporaryDirectory() as tmp:
            explain(models["XGBoost"], features, OUT / label, Path(tmp), label)
            pd.testing.assert_frame_equal(shap, pd.read_csv(Path(tmp) / "shap.csv"),
                                          rtol=1e-5, atol=1e-6)
    print(label, "verified", flush=True)
    return dict(rotation=label, folds=len(fold), predictions=len(p),
                fold_brier=fold.mean(), pooled_brier=pooled, event_rate=p.D_high.mean(),
                mean_probability=p.probability.mean(), top_features=";".join(shap.feature.head(3)))


def validate_delivery(checkpoints=False):
    verify_input_hashes()
    signals, _, folds = load_modeling_inputs()
    targets = pd.read_csv(TARGETS_PATH)
    rows = [check_rotation(r, signals, folds, targets, checkpoints) for r in ["", *SCORES]]
    if render(*reconcile()) != (BUDGET / "table3.md").read_text(encoding="utf-8"):
        raise ValueError("Published Table 3 differs from the final budget data")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", action="store_true", help="Recompute SHAP from local fits")
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    summary = validate_delivery(args.checkpoints)
    args.output.mkdir(exist_ok=False, parents=True)
    summary.to_csv(args.output / "summary.csv", index=False)
