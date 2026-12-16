"""Paired source-group bootstrap comparisons for Scenario A."""

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.stage7_xgb import (
    load_modeling_inputs,
    verify_input_hashes,
    TARGETS_PATH,
)
from src.stage7_table import reference, summarize, MATCH
from src.stage7_report import read_models


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results/2026-12-16"

OUTPUT = ROOT / "reports/scenario_a_model_comparison"

DRAWS = 2000
SEED = 42

METRICS = [
    "mae",
    "rmse",
    "spearman",
    "pr_auc_ap",
]

FILES = [
    RESULTS / "ceyda-rf-scenario-a/predictions.csv.gz",
    RESULTS / "ceyda-cnn-scenario-a/predictions.csv.gz",
    RESULTS / "mine-linear-models/predictions.csv.gz",
    RESULTS / "alperen-stage7/A/predictions.csv.gz",
]

PAIRS = [
    ("RF", "CNN"),
    ("RF", "Ridge"),
    ("RF", "Ridge_Raters"),
    ("RF", "Logistic"),
    ("RF", "XGBoost"),
    ("CNN", "Ridge"),
    ("CNN", "Ridge_Raters"),
    ("CNN", "Logistic"),
    ("CNN", "XGBoost"),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def favored_model(candidate, baseline, metric, low, high):
    if metric in ("mae", "rmse"):
        if high < 0:
            return candidate
        if low > 0:
            return baseline
    else:
        if low > 0:
            return candidate
        if high < 0:
            return baseline

    return "Uncertain"


def main():

    verify_input_hashes()

    _, _, folds = load_modeling_inputs()

    targets = pd.read_csv(TARGETS_PATH)

    expected = reference(folds, targets, "")

    models = read_models(FILES, "", expected)

    assert set(models) == {
        "RF", "CNN", "Ridge",
        "Ridge_Raters", "Logistic", "XGBoost"
    }

    assert len(expected) == 11103
    assert expected.sequence_id.nunique() == 3701
    assert expected.source_record_group.nunique() == 1357

    cache = {}

    for name, frame in models.items():

        assert frame[MATCH].equals(expected[MATCH])

        print(f"Bootstrap: {name}", flush=True)

        scores, boot = summarize(frame, draws=DRAWS)

        assert len(scores) == 15
        assert boot.shape == (DRAWS, len(METRICS))

        cache[name] = (scores, boot)

    rows = []
    draw_frames = []

    for candidate, baseline in PAIRS:

        cs, cb = cache[candidate]
        bs, bb = cache[baseline]

        for i, metric in enumerate(METRICS):

            if "Logistic" in (candidate, baseline):
                if metric != "pr_auc_ap":
                    continue

            candidate_mean = float(cs[metric].mean())
            baseline_mean = float(bs[metric].mean())

            difference = candidate_mean - baseline_mean

            draws = cb[:, i] - bb[:, i]

            assert np.isfinite(draws).all()
            assert np.isfinite(difference)

            low, high = np.quantile(
                draws, [0.025, 0.975]
            )

            rows.append({
                "scenario": "A",
                "candidate": candidate,
                "baseline": baseline,
                "metric": metric,
                "candidate_mean": candidate_mean,
                "baseline_mean": baseline_mean,
                "difference": difference,
                "ci_low": float(low),
                "ci_high": float(high),
                "excludes_zero": bool(low > 0 or high < 0),
                "favored_model": favored_model(
                    candidate, baseline, metric, low, high
                ),
                "n_valid": len(draws),
                "n_draws": DRAWS,
                "seed": SEED,
            })

            draw_frames.append(pd.DataFrame({
                "scenario": "A",
                "candidate": candidate,
                "baseline": baseline,
                "metric": metric,
                "draw_id": np.arange(1, DRAWS + 1),
                "difference": draws,
            }))

    result = pd.DataFrame(rows)
    all_draws = pd.concat(draw_frames, ignore_index=True)

    assert len(result) == 30
    assert len(all_draws) == 60000

    assert not result.duplicated(
        ["candidate", "baseline", "metric"]
    ).any()

    assert not all_draws.duplicated(
        ["candidate", "baseline", "metric", "draw_id"]
    ).any()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    summary_path = OUTPUT / "paired_bootstrap_confidence_intervals.csv"
    draws_path = OUTPUT / "paired_bootstrap_draws.csv.gz"
    manifest_path = OUTPUT / "paired_bootstrap_manifest.json"

    result.to_csv(summary_path, index=False)

    all_draws.to_csv(
        draws_path,
        index=False,
        compression={
            "method": "gzip",
            "mtime": 0,
        },
    )

    manifest = {
        "scenario": "A",
        "analysis": "paired_source_group_bootstrap",
        "models": sorted(models),
        "model_pairs": [list(pair) for pair in PAIRS],
        "metrics": METRICS,
        "n_segments": 3701,
        "n_source_groups": 1357,
        "n_outer_folds": 15,
        "n_predictions_per_model": 11103,
        "n_bootstrap_draws": DRAWS,
        "seed": SEED,
        "confidence_level": 0.95,
        "interval_method": "percentile",
        "aggregation": "equal_weight_outer_fold_mean",
        "resampling_unit": "source_record_group",
        "paired_draws": True,
        "fixed_predictions": True,
        "model_retraining": False,
        "multiple_comparison_adjustment": False,
        "logistic_metrics": ["pr_auc_ap"],
        "difference_direction": "candidate_minus_baseline",
        "implementation": "src.stage7_table.summarize",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in FILES
        },
        "implementation_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                Path(__file__).resolve(),
                ROOT / "src/stage7_table.py",
                ROOT / "src/group_bootstrap.py",
                ROOT / "src/evaluation_metrics.py",
            ]
        },
        "output_sha256": {
            summary_path.name: sha256(summary_path),
            draws_path.name: sha256(draws_path),
        },
    }

    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n===== PAIRED BOOTSTRAP RESULTS =====")

    print(result[
        [
            "candidate",
            "baseline",
            "metric",
            "difference",
            "ci_low",
            "ci_high",
            "favored_model",
            "n_valid",
        ]
    ].to_string(index=False))

    print("\nModels:", len(models))
    print("Model pairs:", len(PAIRS))
    print("Confidence intervals:", len(result))
    print("Saved bootstrap differences:", len(all_draws))
    print("Intervals excluding zero:", result.excludes_zero.sum())

    print("\nSaved:", summary_path)
    print("Saved:", draws_path)
    print("Saved:", manifest_path)

    print("\nPAIRED BOOTSTRAP ANALYSIS: PASS")


if __name__ == "__main__":
    main()
