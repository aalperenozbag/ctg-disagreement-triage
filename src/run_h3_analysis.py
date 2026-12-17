"""Reproduce H3 model-error analyses from held-out predictions.

Run from the repository root with:
    python -m src.run_h3_analysis --output PATH

This module does not retrain models or overwrite existing results.
Bootstrap and publication figures are separate delivery steps.
"""

import argparse

from pathlib import Path
import tempfile
import sys
import numpy as np
import pandas as pd
from scipy import stats
from src.h3_analysis import (
    load_h3_inputs,
    validate_h3_predictions,
    build_heldout_errors,
    aggregate_segment_errors,
    analyze_descriptive_outcome,
    adjust_hypothesis_families,
)


def run_analysis(output):


    print("===== H3 MODEL ERROR ANALYSIS V3 =====")

    segment, folds = load_h3_inputs()

    assert len(segment) == 3701

    assert len(folds) == 55515

    models = [
        "RF", "CNN", "XGBoost",
        "Ridge", "Ridge_Raters",
    ]

    readers = [
        "", "doctor1", "doctor2", "doctor3"
    ]

    root = Path("results/2026-12-16")

    paths = sorted(
        p for p in root.rglob("predictions.csv.gz")
        if "checkpoints" not in p.parts
    )

    assert len(paths) == 16, len(paths)

    experiments = {}

    for path in paths:

        frame = pd.read_csv(path)
        frame["reader"] = frame.reader.fillna("")

        for (model, reader), part in frame.groupby(
            ["model", "reader"]
        ):

            if model == "Logistic":
                continue

            identity = (model, reader)

            assert identity not in experiments, identity
            assert len(part) == 11103, identity

            experiments[identity] = part.copy()

    assert set(experiments) == {
        (model, reader)
        for model in models
        for reader in readers
    }

    print("FINAL FILES: 16/16 PASS")

    print("EXPERIMENT COVERAGE: 20/20 PASS")

    group_tables = []

    test_tables = []

    descriptive_tables = []

    train_only_tables = []

    contrast_rows = []

    prediction_count = 0

    for reader in readers:

        for model in models:

            print(
                "\nAnalyzing:",
                reader or "A",
                model,
                flush=True,
            )

            checked = validate_h3_predictions(
                experiments[(model, reader)],
                segment,
                folds,
                reader=reader,
            )

            errors = build_heldout_errors(
                checked,
                segment,
                folds,
                reader=reader,
            )

            descriptive = aggregate_segment_errors(
                errors,
                scope="descriptive",
            )

            train_only = aggregate_segment_errors(
                errors,
                scope="train_only",
            )

            assert len(checked) == 11103
            assert len(descriptive) == 3701
            assert not descriptive.sequence_id.duplicated().any()
            assert descriptive.prediction_count.eq(3).all()
            assert train_only.prediction_count.sum() == 11103

            independent_mae = np.mean(
                np.abs(
                    checked.y_pred.to_numpy()
                    - checked.y_true.to_numpy()
                )
            )

            np.testing.assert_allclose(
                descriptive.segment_mae.mean(),
                independent_mae,
                atol=1e-10,
                rtol=0,
            )

            np.testing.assert_allclose(
                np.average(
                    train_only.segment_mae,
                    weights=train_only.prediction_count,
                ),
                independent_mae,
                atol=1e-10,
                rtol=0,
            )

            # Correct outcome type verified against H3 source.
            groups, tests = analyze_descriptive_outcome(
                descriptive,
                value_column="segment_mae",
                reader=reader,
                model=model,
                outcome_type="prediction_error",
            )

            assert len(groups) == 3
            assert len(tests) == 2

            low, medium, high = [
                descriptive.loc[
                    descriptive.missingness_group == group,
                    "segment_mae",
                ].to_numpy()
                for group in ["Low", "Medium", "High"]
            ]

            assert [len(low), len(medium), len(high)] == [
                1264, 1221, 1216
            ]

            kw = stats.kruskal(low, medium, high)

            spearman = stats.spearmanr(
                descriptive.fhr_missing_ratio,
                descriptive.segment_mae,
            )

            epsilon_squared = np.clip(
                (kw.statistic - 2) / (3701 - 3),
                0,
                1,
            )

            kw_row = tests.loc[
                tests.test.eq("kruskal_wallis")
            ].iloc[0]

            sp_row = tests.loc[
                tests.test.eq("spearman")
            ].iloc[0]

            np.testing.assert_allclose(
                [
                    kw_row.h_statistic,
                    kw_row.p_value,
                    kw_row.epsilon_squared,
                    sp_row.spearman_rho,
                    sp_row.p_value,
                ],
                [
                    kw.statistic,
                    kw.pvalue,
                    epsilon_squared,
                    spearman.statistic,
                    spearman.pvalue,
                ],
                atol=0,
                rtol=1e-10,
            )

            difference = high.mean() - low.mean()

            relative = (
                100 * difference / low.mean()
                if low.mean() > 0
                else np.nan
            )

            scenario = "B" if reader else "A"

            contrast_rows.append({
                "scenario": scenario,
                "reader": reader,
                "model": model,
                "low_mae": low.mean(),
                "medium_mae": medium.mean(),
                "high_mae": high.mean(),
                "high_minus_low": difference,
                "relative_change_pct": relative,
                "pooled_mae": independent_mae,
                "kruskal_h": kw.statistic,
                "kruskal_p": kw.pvalue,
                "epsilon_squared": epsilon_squared,
                "spearman_rho": spearman.statistic,
                "spearman_p": spearman.pvalue,
            })

            group_tables.append(groups)
            test_tables.append(tests)
            descriptive_tables.append(descriptive)
            train_only_tables.append(train_only)

            prediction_count += len(checked)

            print(
                f"Low={low.mean():.6f} "
                f"Medium={medium.mean():.6f} "
                f"High={high.mean():.6f} "
                f"High-Low={difference:+.6f} "
                f"rho={spearman.statistic:+.6f} "
                "PASS"
            )

    groups = pd.concat(
        group_tables, ignore_index=True
    )

    tests = adjust_hypothesis_families(
        pd.concat(test_tables, ignore_index=True)
    )

    descriptive = pd.concat(
        descriptive_tables, ignore_index=True
    )

    train_only = pd.concat(
        train_only_tables, ignore_index=True
    )

    contrasts = pd.DataFrame(contrast_rows)

    assert prediction_count == 222060

    assert len(groups) == 60

    assert len(tests) == 40

    assert len(descriptive) == 74020

    assert len(train_only) == 74960

    assert len(contrasts) == 20

    print("\n===== DESCRIPTIVE RESULTS =====")

    print(contrasts.to_string(index=False))

    print("\n===== GROUP SUMMARY =====")

    print(groups.to_string(index=False))

    print("\n===== STATISTICAL TESTS =====")

    print(tests.to_string(index=False))

    print("\n===== HIGH VS LOW ERROR DIRECTION =====")

    for scenario, part in contrasts.groupby("scenario"):

        print(
            scenario,
            "Higher error in High:",
            int(part.high_minus_low.gt(0).sum()),
            "/",
            len(part),
        )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    tables = {
        "model_error_group_summary.csv": groups,
        "model_error_statistical_tests.csv": tests,
        "model_error_contrasts.csv": contrasts,
        "descriptive_segment_errors.csv": descriptive,
        "train_only_segment_errors.csv": train_only,
    }

    print("\n===== SAVE RESULTS =====")

    for name, table in tables.items():

        path = output / name
        table.to_csv(path, index=False)

        print(path, "rows:", len(table))



    print("\n===== FINAL VALIDATION =====")

    print("Experiments: 20/20")

    print("Held-out predictions:", prediction_count)

    print("Descriptive segment rows:", len(descriptive))

    print("Train-only segment rows:", len(train_only))

    print("Group summary rows:", len(groups))

    print("Statistical tests:", len(tests))

    print("Pooled MAE preservation: 20/20 PASS")

    print("Independent SciPy validation: 20/20 PASS")

    print("Output directory:", output)

    print("Analysis status: EXPLORATORY")

    print("Model retraining: NO")

    print("Source-group bootstrap: PENDING")

    print("H3 MODEL ERROR ANALYSIS: PASS")


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce H3 model-error analysis."
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory; must not exist.",
    )
    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists.")

    run_analysis(args.output)


if __name__ == "__main__":
    main()
