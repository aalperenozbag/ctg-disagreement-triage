"""Stage 3: fixed CTG disagreement targets and train-only target helpers."""

from pathlib import Path

import numpy as np
import pandas as pd

from eda_scores import load_scores, SCORE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGETS_PATH = PROJECT_ROOT / "results" / "targets.csv"
ID_COLUMNS = ["sequence_id", "source_record_group"]
DB_COLUMNS = [f"D_B_{doctor}" for doctor in SCORE_COLUMNS]
FIXED_TARGET_COLUMNS = ["D_SD", "D_range", *DB_COLUMNS]
OUTPUT_COLUMNS = [*ID_COLUMNS, *SCORE_COLUMNS, "doctoravg", *FIXED_TARGET_COLUMNS]


def get_scores(df):
    """Return the three original expert scores after validation."""
    scores = df[SCORE_COLUMNS].astype(float)
    if scores.empty or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Expert scores must be non-empty and finite.")
    if not ((scores >= 0) & (scores <= 100)).all().all():
        raise ValueError("Expert scores must be in [0, 100].")
    return scores


def calculate_d_sd(scores):
    """Sample standard deviation of the three scores for each segment."""
    return scores[SCORE_COLUMNS].std(axis=1, ddof=1)


def calculate_d_range(scores):
    """Maximum minus minimum expert score for each segment."""
    scores = scores[SCORE_COLUMNS]
    return scores.max(axis=1) - scores.min(axis=1)


def calculate_d_b(scores, first_reader):
    """Mean absolute deviation from a selected first reader to the other two."""
    if first_reader not in SCORE_COLUMNS:
        raise ValueError(f"Unknown reader: {first_reader}")
    others = [doctor for doctor in SCORE_COLUMNS if doctor != first_reader]
    return scores[others].sub(scores[first_reader], axis=0).abs().mean(axis=1)


def build_targets(df):
    """Build fixed targets and references, keeping one row per sequence ID."""
    if df[ID_COLUMNS].isna().any().any():
        raise ValueError("Missing identifiers.")
    if df["sequence_id"].duplicated().any():
        raise ValueError("Duplicate sequence IDs.")

    scores = get_scores(df)
    doctoravg = scores.mean(axis=1)
    provided_avg = df["doctoravg"].to_numpy(dtype=float)
    if not np.allclose(provided_avg, doctoravg, atol=1e-6, rtol=0):
        raise ValueError("doctoravg does not match the three-score mean.")

    targets = df[ID_COLUMNS].copy()
    targets[SCORE_COLUMNS] = scores
    targets["doctoravg"] = doctoravg
    targets["D_SD"] = calculate_d_sd(scores)
    targets["D_range"] = calculate_d_range(scores)
    for reader in SCORE_COLUMNS:
        targets[f"D_B_{reader}"] = calculate_d_b(scores, reader)

    values = targets[FIXED_TARGET_COLUMNS].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Targets must be finite and non-negative.")
    if (targets["D_SD"] > targets["D_range"] + 1e-10).any():
        raise ValueError("D_SD cannot exceed D_range for three scores.")
    for name in DB_COLUMNS:
        if (targets[name] > targets["D_range"] + 1e-10).any():
            raise ValueError(f"{name} cannot exceed D_range.")
    return targets[OUTPUT_COLUMNS]


# Train-only helpers for the next integration step. Never fit on all data.
def fit_high_threshold(train_df, quantile=0.80):
    """Learn the disagreement threshold from the training rows only."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between zero and one.")
    train_sd = calculate_d_sd(get_scores(train_df))
    return float(train_sd.quantile(quantile, interpolation="linear"))


def apply_high_threshold(df, threshold):
    """Apply a previously fitted threshold; ties at the boundary are positive."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid D_high threshold.")
    return (calculate_d_sd(get_scores(df)) >= threshold).astype(int).rename("D_high")


def fit_rater_bias(train_df):
    """Learn each rater's mean deviation from the segment mean on training only."""
    scores = get_scores(train_df)
    return scores.sub(scores.mean(axis=1), axis=0).mean(axis=0)


def apply_rater_bias(df, bias):
    """Compute D_adj with previously learned biases, without clipping scores."""
    scores = get_scores(df)
    bias = pd.Series(bias, dtype=float).reindex(SCORE_COLUMNS)
    if not np.isfinite(bias.to_numpy()).all():
        raise ValueError("A finite bias is required for each doctor.")
    adjusted_scores = scores.sub(bias, axis=1)
    return calculate_d_sd(adjusted_scores).rename("D_adj")


def build_fold_targets(train_df, eval_df, quantile=0.80):
    """Fit on one training fold, then label train/evaluation rows separately."""
    train_targets = build_targets(train_df)
    eval_targets = build_targets(eval_df)
    if set(train_targets["sequence_id"]) & set(eval_targets["sequence_id"]):
        raise ValueError("Train/evaluation sequence overlap.")
    if set(train_targets["source_record_group"]) & set(eval_targets["source_record_group"]):
        raise ValueError("Train/evaluation source group overlap.")

    threshold = fit_high_threshold(train_df, quantile)
    bias = fit_rater_bias(train_df)
    for targets, data in [(train_targets, train_df), (eval_targets, eval_df)]:
        targets["D_high"] = apply_high_threshold(data, threshold)
        targets["D_adj"] = apply_rater_bias(data, bias)

    return train_targets, eval_targets, threshold, bias


def main():
    """Generate and verify the fixed target table for the known dataset version."""
    df = load_scores()
    targets = build_targets(df)
    n_groups = targets["source_record_group"].nunique()
    if len(targets) != 3701 or n_groups != 1357:
        raise ValueError(f"Unexpected dataset version: {len(targets)} rows, {n_groups} groups.")

    TARGETS_PATH.parent.mkdir(parents=True, exist_ok=True)
    targets.to_csv(TARGETS_PATH, index=False)

    # Read the saved output to confirm row count, schema, IDs and numeric values.
    saved = pd.read_csv(TARGETS_PATH)
    pd.testing.assert_frame_equal(
        saved, targets.reset_index(drop=True), check_dtype=False,
        check_exact=False, atol=1e-10, rtol=0,
    )
    print(f"Loaded {len(targets)} segments and {n_groups} source groups.")
    print("\n--- FIRST FIVE TARGET ROWS ---")
    print(targets.head().round(6).to_string(index=False))
    print("\n--- FIXED TARGET SUMMARY ---")
    print(targets[["doctoravg", *FIXED_TARGET_COLUMNS]].describe().round(6).to_string())
    print(f"\nSaved and verified: {TARGETS_PATH}")
    print("Unique sequence IDs:", targets["sequence_id"].nunique())
    print("Missing target values:", targets[FIXED_TARGET_COLUMNS].isna().sum().sum())
    print("D_high and D_adj are intentionally not saved as global targets.")
    print("Stage 3 fixed targets completed successfully.")


if __name__ == "__main__":
    main()
