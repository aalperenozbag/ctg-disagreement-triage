"""Reproduce H3 source-group bootstrap results."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.h3_analysis import (
    load_h3_inputs,
    build_descriptive_strata,
    bootstrap_descriptive_contrasts,
    bootstrap_train_only_contrasts,
    target_for_reader,
)

N_BOOTSTRAP = 2000
SEED = 42
CONFIDENCE = 0.95

READERS = ("", "doctor1", "doctor2", "doctor3")

MODELS = (
    "RF",
    "CNN",
    "XGBoost",
    "Ridge",
    "Ridge_Raters",
)

IDENTITY = [
    "scenario",
    "reader",
    "model",
    "target",
    "outcome_type",
    "threshold_scope",
]

SUMMARY_KEYS = IDENTITY + ["statistic"]
DRAW_KEYS = SUMMARY_KEYS + ["bootstrap_id"]


def verify_inputs(root):
    checksums = pd.read_csv(
        root / "artifact_checksums.csv"
    )

    assert not checksums.file.duplicated().any()

    required = {
        "descriptive_segment_errors.csv.gz",
        "train_only_segment_errors.csv.gz",
        "bootstrap_draws.csv.gz",
        "bootstrap_summary.csv",
        "high_low_contrasts.csv",
        "train_only_sensitivity.csv",
    }

    assert required.issubset(set(checksums.file))

    for row in checksums.itertuples(index=False):
        path = root / row.file

        assert path.is_file()
        assert path.stat().st_size == row.bytes

        digest = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        assert digest == row.sha256, row.file

    print("SOURCE ARTIFACT INTEGRITY: PASS")


def read_table(path):
    return pd.read_csv(
        path,
        low_memory=False,
        keep_default_na=False,
    )


def attach_metadata(
    summary,
    draws,
    reader,
    model,
    target,
    outcome_type,
    scope,
):
    metadata = {
        "scenario": "B" if reader else "A",
        "reader": reader,
        "model": model,
        "target": target,
        "outcome_type": outcome_type,
        "threshold_scope": scope,
    }

    summary = summary.copy()
    draws = draws.copy()

    assert len(summary) == 6
    assert draws.shape == (N_BOOTSTRAP, 6)

    draws.insert(
        0,
        "bootstrap_id",
        np.arange(1, N_BOOTSTRAP + 1),
    )

    draws = draws.melt(
        id_vars=["bootstrap_id"],
        var_name="statistic",
        value_name="bootstrap_estimate",
    )

    for key, value in metadata.items():
        if key in summary.columns:
            assert summary[key].fillna("").eq(value).all()

        summary[key] = value
        draws[key] = value

    summary["proposed_primary_contrast"] = (
        summary.statistic.eq("High_minus_Low")
    )

    assert summary.n_valid.eq(N_BOOTSTRAP).all()

    assert np.isfinite(
        draws.bootstrap_estimate
    ).all()

    return summary, draws


def select_experiment(frame, reader, model):
    result = frame.loc[
        frame.reader.eq(reader)
        & frame.model.eq(model)
    ].copy()

    assert result.sequence_id.nunique() == 3701
    assert result.source_record_group.nunique() == 1357

    return result


def build_results(root):
    verify_inputs(root)

    segment, folds = load_h3_inputs()

    descriptive, thresholds = (
        build_descriptive_strata(segment)
    )

    assert len(descriptive) == 3701

    errors = read_table(
        root / "descriptive_segment_errors.csv.gz"
    )

    train_only = read_table(
        root / "train_only_segment_errors.csv.gz"
    )

    assert len(errors) == 74020
    assert len(train_only) == 74960

    summaries = []
    distributions = []

    settings = {
        "n_bootstrap": N_BOOTSTRAP,
        "seed": SEED,
        "confidence": CONFIDENCE,
        "min_valid_fraction": 0.95,
    }

    print("\n===== TRUE DISAGREEMENT =====")

    for reader in READERS:
        target = target_for_reader(reader)

        summary, draws = (
            bootstrap_descriptive_contrasts(
                descriptive,
                value_column=target,
                **settings,
            )
        )

        summary, draws = attach_metadata(
            summary,
            draws,
            reader,
            "",
            target,
            "true_disagreement",
            "full_dataset_descriptive",
        )

        summaries.append(summary)
        distributions.append(draws)

        print(target, "PASS")

    print("\n===== MODEL ERROR BOOTSTRAP =====")

    for reader in READERS:
        target = target_for_reader(reader)

        for model in MODELS:
            frame = select_experiment(
                errors, reader, model
            )

            assert len(frame) == 3701
            assert frame.prediction_count.sum() == 11103

            summary, draws = (
                bootstrap_descriptive_contrasts(
                    frame,
                    value_column="segment_mae",
                    **settings,
                )
            )

            summary, draws = attach_metadata(
                summary,
                draws,
                reader,
                model,
                target,
                "prediction_error",
                "full_dataset_descriptive",
            )

            summaries.append(summary)
            distributions.append(draws)

            print(reader or "A", model, "PASS")

    print("\n===== TRAIN-ONLY SENSITIVITY =====")

    for reader in READERS:
        target = target_for_reader(reader)

        for model in MODELS:
            frame = select_experiment(
                train_only, reader, model
            )

            assert len(frame) == 3748
            assert frame.prediction_count.sum() == 11103

            summary, draws = (
                bootstrap_train_only_contrasts(
                    frame,
                    **settings,
                )
            )

            summary, draws = attach_metadata(
                summary,
                draws,
                reader,
                model,
                target,
                "prediction_error",
                "outer_train_only",
            )

            summaries.append(summary)
            distributions.append(draws)

            print(reader or "A", model, "PASS")

    summary = pd.concat(
        summaries, ignore_index=True
    )

    draws = pd.concat(
        distributions, ignore_index=True
    )

    assert len(summary) == 264
    assert len(draws) == 528000

    assert not summary.duplicated(
        SUMMARY_KEYS
    ).any()

    assert not draws.duplicated(
        DRAW_KEYS
    ).any()

    high_low = summary.loc[
        summary.statistic.eq("High_minus_Low")
    ].copy()

    high_low["ci_excludes_zero"] = (
        high_low.ci_lower.gt(0)
        | high_low.ci_upper.lt(0)
    )

    assert len(high_low) == 44

    keys = ["scenario", "reader", "model", "target"]

    values = [
        "point_estimate",
        "ci_lower",
        "ci_upper",
    ]

    error_contrasts = high_low.loc[
        high_low.outcome_type.eq("prediction_error")
    ]

    full = error_contrasts.loc[
        error_contrasts.threshold_scope.eq(
            "full_dataset_descriptive"
        ),
        keys + values,
    ].rename(columns={
        "point_estimate": "descriptive_high_minus_low",
        "ci_lower": "descriptive_ci_lower",
        "ci_upper": "descriptive_ci_upper",
    })

    train = error_contrasts.loc[
        error_contrasts.threshold_scope.eq(
            "outer_train_only"
        ),
        keys + values,
    ].rename(columns={
        "point_estimate": "train_only_high_minus_low",
        "ci_lower": "train_only_ci_lower",
        "ci_upper": "train_only_ci_upper",
    })

    sensitivity = full.merge(
        train,
        on=keys,
        validate="one_to_one",
    )

    sensitivity["same_direction"] = (
        np.sign(sensitivity.descriptive_high_minus_low)
        == np.sign(sensitivity.train_only_high_minus_low)
    )

    assert len(sensitivity) == 20

    return {
        "bootstrap_summary.csv": summary,
        "bootstrap_draws.csv.gz": draws,
        "high_low_contrasts.csv": high_low,
        "train_only_sensitivity.csv": sensitivity,
    }


def compare_tables(actual, expected, keys):
    assert set(actual.columns) == set(expected.columns)
    assert len(actual) == len(expected)

    assert not actual.duplicated(keys).any()
    assert not expected.duplicated(keys).any()

    actual = actual.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)

    for column in expected.columns:
        left = actual[column]
        right = expected[column]

        if pd.api.types.is_bool_dtype(right):
            np.testing.assert_array_equal(
                left.to_numpy(),
                right.to_numpy(),
            )

        elif pd.api.types.is_numeric_dtype(right):
            np.testing.assert_allclose(
                left.to_numpy(dtype=float),
                right.to_numpy(dtype=float),
                atol=1e-10,
                rtol=0,
                equal_nan=True,
                err_msg=column,
            )

        elif column in {
            "n_segment_stratum_rows",
            "n_predictions",
        }:
            np.testing.assert_allclose(
                pd.to_numeric(
                    left.replace("", np.nan)
                ).to_numpy(dtype=float),
                pd.to_numeric(
                    right.replace("", np.nan)
                ).to_numpy(dtype=float),
                atol=0,
                rtol=0,
                equal_nan=True,
                err_msg=column,
            )

        else:
            np.testing.assert_array_equal(
                left.fillna("").astype(str).to_numpy(),
                right.fillna("").astype(str).to_numpy(),
                err_msg=column,
            )


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce H3 source-group bootstrap."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("reports/h3_analysis"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(args.output)

    tables = build_results(args.input)

    keys = {
        "bootstrap_summary.csv": SUMMARY_KEYS,
        "bootstrap_draws.csv.gz": DRAW_KEYS,
        "high_low_contrasts.csv": SUMMARY_KEYS,
        "train_only_sensitivity.csv": [
            "scenario", "reader", "model", "target"
        ],
    }

    print("\n===== NUMERICAL REPRODUCTION =====")

    for name, frame in tables.items():
        expected = read_table(args.input / name)

        compare_tables(
            frame,
            expected,
            keys[name],
        )

        print(name, len(frame), "REPRODUCTION PASS")

    args.output.mkdir(parents=True, exist_ok=False)

    for name, frame in tables.items():
        frame.to_csv(
            args.output / name,
            index=False,
        )

    print("\n===== FINAL SUMMARY =====")
    print("True disagreement experiments: 4/4")
    print("Descriptive error experiments: 20/20")
    print("Train-only error experiments: 20/20")
    print("Bootstrap repetitions: 2000")
    print("Bootstrap estimates: 528000/528000 PASS")
    print("Confidence intervals: 264/264 PASS")
    print("High-low contrasts: 44/44 PASS")
    print("Sensitivity comparisons: 20/20 PASS")
    print("Reproduced tables: 4/4 PASS")
    print("Bootstrap resampling rerun: YES")
    print("Model retraining: NO")
    print("Analysis status: EXPLORATORY")
    print("Output:", args.output.resolve())

    print("\nH3 BOOTSTRAP REPRODUCTION: PASS")


if __name__ == "__main__":
    main()
