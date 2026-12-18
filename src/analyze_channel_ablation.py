"""Turn 6: paired source-group channel ablation analysis."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.group_bootstrap import (
    align_predictions,
    paired_group_bootstrap,
)

from src.prepare_modeling_dataset import verify_input_hashes
import src.group_bootstrap as group_bootstrap


def stable_weighted_mean(weights, values):
    total = weights.sum(axis=1)

    numerator = np.sum(
        weights * values[None, :],
        axis=1,
        dtype=np.float64,
    )

    return np.divide(
        numerator,
        total,
        out=np.full(len(weights), np.nan),
        where=total > 0,
    )


# Numerically validated alternative to matrix multiplication.
# The shared bootstrap source file remains unchanged.
group_bootstrap._weighted_mean = stable_weighted_mean



ROOT = Path(__file__).resolve().parent.parent
LEGACY = ROOT / "results/2026-12-16"
ABLATION = ROOT / "results/channel_ablation"

METRICS = ("mae", "rmse", "spearman", "pr_auc_ap")

PAIRS = (
    ("fhr_only", "fhr_ua"),
    ("fhr_ua", "full"),
    ("fhr_only", "full"),
)

SCENARIOS = (
    "a",
    "b-doctor1",
    "b-doctor2",
    "b-doctor3",
)

SEED = 42
CONFIDENCE = 0.95
MIN_VALID = 0.95


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_predictions(model, scenario, condition):

    name = f"{model}-scenario-{scenario}"

    if condition == "full":
        folder = LEGACY / f"ceyda-{name}"
    else:
        folder = ABLATION / f"{name}-{condition}"

    manifest_path = folder / "run.json"

    run = json.loads(manifest_path.read_text())

    path = folder / "predictions.csv.gz"

    if not path.exists():
        path = folder / "predictions.csv"

    pred = pd.read_csv(path)

    assert run["status"] == "completed"
    assert run["completed_folds"] == 15

    assert len(pred) == 11103
    assert pred.sequence_id.nunique() == 3701
    assert pred.source_record_group.nunique() == 1357

    assert pred.model.eq(model.upper()).all()

    expected_scenario = "A" if scenario == "a" else "B"

    expected_reader = (
        "" if scenario == "a" else scenario[2:]
    )

    expected_target = (
        "D_SD" if scenario == "a"
        else f"D_B_{expected_reader}"
    )

    assert pred.scenario.eq(expected_scenario).all()

    assert pred.reader.fillna("").eq(
        expected_reader
    ).all()

    assert pred.target.eq(expected_target).all()

    return pred, path, manifest_path


def favored_condition(metric, baseline, candidate, low, high):

    if not np.isfinite([low, high]).all():
        return "Unavailable"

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

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
    )

    args = parser.parse_args()

    n_boot = 20 if args.pilot else 2000

    output = ROOT / "reports" / (
        "channel_ablation_bootstrap_pilot"
        if args.pilot
        else "channel_ablation_analysis"
    )

    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}"
        )

    verify_input_hashes()

    start = time.perf_counter()

    tables = {}
    input_hashes = {}

    print("===== INPUT VALIDATION =====")

    for model in ("rf", "cnn"):
        for scenario in SCENARIOS:
            for condition in ("fhr_only", "fhr_ua", "full"):

                pred, path, manifest = load_predictions(
                    model, scenario, condition
                )

                tables[model, scenario, condition] = pred

                for source in (path, manifest):
                    input_hashes[
                        str(source.relative_to(ROOT))
                    ] = sha256(source)

                print(
                    model, scenario, condition,
                    "PASS", flush=True
                )

    assert len(tables) == 24

    jobs = [
        (model, scenario, baseline, candidate)
        for model in ("rf", "cnn")
        for scenario in SCENARIOS
        for baseline, candidate in PAIRS
    ]

    # Pilot covers both models and both scenarios.
    if args.pilot:
        jobs = [
            ("rf", "a", "fhr_only", "fhr_ua"),
            ("cnn", "b-doctor1", "fhr_ua", "full"),
        ]

    summaries = []
    all_draws = []

    output.mkdir(parents=True, exist_ok=False)

    for i, (model, scenario, baseline, candidate) in enumerate(
        jobs, start=1
    ):

        job_start = time.perf_counter()

        print(
            f"\n[{i}/{len(jobs)}] "
            f"{model.upper()} / {scenario} / "
            f"{candidate} minus {baseline}",
            flush=True,
        )

        base = tables[model, scenario, baseline]
        cand = tables[model, scenario, candidate]

        matched = align_predictions(base, cand)

        assert len(matched) == 11103

        summary, draws = paired_group_bootstrap(
            base,
            cand,
            n_boot=n_boot,
            seed=SEED,
            confidence=CONFIDENCE,
            metrics=METRICS,
            min_valid_fraction=MIN_VALID,
            batch_size=32,
        )

        assert len(summary) == 4
        assert len(draws) == n_boot

        assert summary.n_groups.eq(1357).all()
        assert summary.n_outer_folds.eq(15).all()
        assert summary.n_paired_rows.eq(11103).all()

        summary = summary.rename(columns={
            "baseline": "baseline_mean",
            "candidate": "candidate_mean",
        })

        summary["model"] = model.upper()
        summary["scenario"] = scenario
        summary["baseline_condition"] = baseline
        summary["candidate_condition"] = candidate

        summary["analysis_role"] = (
            "primary" if scenario == "a"
            else "supplementary"
        )

        summary["excludes_zero"] = (
            summary["ci_available"]
            & (
                (summary.difference_ci_low > 0)
                | (summary.difference_ci_high < 0)
            )
        )

        summary["favored_condition"] = [
            favored_condition(
                row.metric,
                baseline,
                candidate,
                row.difference_ci_low,
                row.difference_ci_high,
            )
            for row in summary.itertuples()
        ]

        summaries.append(summary)

        for metric in METRICS:

            all_draws.append(pd.DataFrame({
                "model": model.upper(),
                "scenario": scenario,
                "baseline_condition": baseline,
                "candidate_condition": candidate,
                "metric": metric,
                "draw_id": draws["draw"],
                "baseline_value": draws[
                    f"{metric}_baseline"
                ],
                "candidate_value": draws[
                    f"{metric}_candidate"
                ],
                "difference": draws[
                    f"{metric}_difference"
                ],
            }))

        print(summary[[
            "metric",
            "difference",
            "difference_ci_low",
            "difference_ci_high",
            "n_valid",
            "favored_condition",
        ]].to_string(index=False))

        print(
            "Elapsed seconds:",
            round(time.perf_counter() - job_start, 2),
            flush=True,
        )

        # Preserve completed comparisons during execution.
        pd.concat(summaries, ignore_index=True).to_csv(
            output / "partial_summary.csv",
            index=False,
        )

    result = pd.concat(summaries, ignore_index=True)

    draws = pd.concat(all_draws, ignore_index=True)

    assert len(result) == len(jobs) * 4
    assert len(draws) == len(jobs) * 4 * n_boot

    keys = [
        "model",
        "scenario",
        "baseline_condition",
        "candidate_condition",
        "metric",
    ]

    assert not result.duplicated(keys).any()

    assert not draws.duplicated(
        keys + ["draw_id"]
    ).any()

    # Verify that existing prediction and manifest files
    # have not changed during the analysis.
    for relative, expected in input_hashes.items():
        assert sha256(ROOT / relative) == expected

    summary_path = (
        output / "paired_bootstrap_confidence_intervals.csv"
    )

    draws_path = (
        output / "paired_bootstrap_draws.csv.gz"
    )

    result.to_csv(summary_path, index=False)

    draws.to_csv(
        draws_path,
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    manifest = {
        "analysis": "channel_ablation",
        "pilot": args.pilot,
        "status": "completed",
        "n_experiments": 24,
        "n_comparisons": len(jobs),
        "n_confidence_intervals": len(result),
        "n_bootstrap_draws": n_boot,
        "n_source_groups": 1357,
        "n_segments": 3701,
        "n_outer_folds": 15,
        "seed": SEED,
        "confidence_level": CONFIDENCE,
        "min_valid_fraction": MIN_VALID,
        "metrics": list(METRICS),
        "aggregation": "equal_weight_outer_fold_mean",
        "interval_method": "percentile",
        "resampling_unit": "source_record_group",
        "paired_draws": True,
        "fixed_predictions": True,
        "model_retraining": False,
        "multiple_comparison_adjustment": False,
        "difference_direction": "candidate_minus_baseline",
        "primary_scenario": "A",
        "supplementary_scenario": "B",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "input_sha256": input_hashes,
        "implementation_sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in (
                Path(__file__).resolve(),
                ROOT / "src/group_bootstrap.py",
                ROOT / "src/evaluation_metrics.py",
            )
        },
        "output_sha256": {
            summary_path.name: sha256(summary_path),
            draws_path.name: sha256(draws_path),
        },
        "elapsed_seconds": time.perf_counter() - start,
    }

    (output / "bootstrap_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    (output / "partial_summary.csv").unlink()

    print("\n===== FINAL BOOTSTRAP SUMMARY =====")
    print("Comparisons:", len(jobs))
    print("Confidence intervals:", len(result))
    print("Available intervals:", result.ci_available.sum())
    print("Intervals excluding zero:", result.excludes_zero.sum())
    print("Bootstrap difference rows:", len(draws))
    print("Input integrity: PASS")
    print("Model retraining: NO")
    print("Elapsed seconds:", round(time.perf_counter() - start, 2))
    print("Output:", output)

    print(
        "BOOTSTRAP PILOT: COMPLETE"
        if args.pilot
        else "CHANNEL ABLATION BOOTSTRAP: COMPLETE"
    )


if __name__ == "__main__":
    main()
