"""Validate Stage 3 targets on the team's shared outer and inner folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from targets import (
    PROJECT_ROOT, TARGETS_PATH, ID_COLUMNS, OUTPUT_COLUMNS, SCORE_COLUMNS,
    build_targets, build_fold_targets,
)

FOLDS_PATH = PROJECT_ROOT / "results" / "folds.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "stage-3" / "fold_target_validation.csv"
FOLD_COLUMNS = [*ID_COLUMNS, "repeat", "seed", "outer_fold", "outer_role", "inner_fold"]
SEEDS = {1: 42, 2: 43, 3: 44}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(targets_path, folds_path):
    targets = pd.read_csv(targets_path)
    require(list(targets.columns) == OUTPUT_COLUMNS, "Unexpected fixed-target schema.")
    require(len(targets) == 3701 and targets[ID_COLUMNS[1]].nunique() == 1357,
            "Unexpected target dataset version.")
    pd.testing.assert_frame_equal(targets, build_targets(targets),
                                  check_dtype=False, rtol=0, atol=1e-10)
    folds = pd.read_csv(folds_path, dtype={"inner_fold": "Int64"})
    require(set(folds.columns) == set(FOLD_COLUMNS), "Unexpected folds schema.")
    require(len(folds) == len(targets) * 15, "Expected 55,515 fold assignments.")
    require(not folds.drop(columns="inner_fold").isna().any().any(), "Missing fold identifiers or roles.")
    require(set(folds["repeat"]) == set(SEEDS), "Expected three repetitions.")
    joined = folds.merge(targets, on=ID_COLUMNS, how="left", validate="many_to_one", indicator=True)
    require(joined["_merge"].eq("both").all(), "Fold IDs/groups do not match targets.")
    return targets, joined.drop(columns="_merge")


def check_partition(train, evaluation, expected_ids):
    train_ids = set(train["sequence_id"])
    eval_ids = set(evaluation["sequence_id"])
    require(len(train) > 0 and len(evaluation) > 0, "Empty partition.")
    require(len(train_ids) == len(train) and len(eval_ids) == len(evaluation), "Duplicate segment ID.")
    require(train_ids.isdisjoint(eval_ids) and train_ids | eval_ids == expected_ids,
            "Invalid partition coverage.")
    require(set(train["source_record_group"]).isdisjoint(evaluation["source_record_group"]),
            "Source group overlap.")


def validate_targets(train, evaluation, repeat, seed, outer_fold, inner_fold=None):
    """Exercise existing target helpers, using independent training-only references."""
    train = train[OUTPUT_COLUMNS].reset_index(drop=True)
    evaluation = evaluation[OUTPUT_COLUMNS].reset_index(drop=True)
    tr, ev, threshold, bias = build_fold_targets(train, evaluation)

    scores = train[SCORE_COLUMNS].to_numpy(float)
    expected_threshold = np.quantile(np.std(scores, axis=1, ddof=1), 0.8)
    expected_bias = (scores - scores.mean(axis=1, keepdims=True)).mean(axis=0)
    np.testing.assert_allclose(threshold, expected_threshold, rtol=0, atol=1e-10)
    np.testing.assert_allclose(bias.reindex(SCORE_COLUMNS), expected_bias, rtol=0, atol=1e-10)
    np.testing.assert_allclose(bias.sum(), 0, rtol=0, atol=1e-10)

    # Match train.py: threshold and labels computed directly from stored D_SD.
    cutoff_k0 = train["D_SD"].quantile(0.8)
    for data, result in [(train, tr), (evaluation, ev)]:
        np.testing.assert_allclose(result["D_SD"], data["D_SD"], rtol=0, atol=1e-10)
        expected_high = data["D_SD"].ge(cutoff_k0).astype(int)
        np.testing.assert_array_equal(result["D_high"], expected_high)
        corrected = data[SCORE_COLUMNS].to_numpy(float) - expected_bias
        np.testing.assert_allclose(result["D_adj"], corrected.std(axis=1, ddof=1),
                                   rtol=0, atol=1e-10)
        require(np.isfinite(result["D_adj"]).all() and result["D_adj"].ge(0).all(),
                "Invalid adjusted disagreement.")

    # Change evaluation labels only. Fitted parameters and training targets must stay fixed.
    altered = evaluation.copy()
    altered[SCORE_COLUMNS] = 50.0
    altered["doctoravg"] = 50.0
    altered_train, _, altered_threshold, altered_bias = build_fold_targets(train, altered)
    pd.testing.assert_frame_equal(tr, altered_train)
    np.testing.assert_equal(threshold, altered_threshold)
    pd.testing.assert_series_equal(bias, altered_bias)

    return {
        "repeat": repeat, "seed": seed, "outer_fold": outer_fold,
        "level": "outer" if inner_fold is None else "inner", "inner_fold": inner_fold,
        "evaluation_role": "test" if inner_fold is None else "validation",
        "train_n": len(train), "evaluation_n": len(evaluation),
        "train_groups": train["source_record_group"].nunique(),
        "evaluation_groups": evaluation["source_record_group"].nunique(),
        "group_overlap": 0, "D_high_threshold": threshold,
        **{f"bias_{doctor}": float(bias[doctor]) for doctor in SCORE_COLUMNS},
        "train_high_rate": tr["D_high"].mean(), "evaluation_high_rate": ev["D_high"].mean(),
        "train_mean_D_SD": tr["D_SD"].mean(), "evaluation_mean_D_SD": ev["D_SD"].mean(),
        "train_mean_D_adj": tr["D_adj"].mean(), "evaluation_mean_D_adj": ev["D_adj"].mean(),
        "K0_label_match": True, "train_only_invariance": True, "passed": True,
    }


def validate_all_folds(targets, joined):
    rows = []
    expected_ids = set(targets["sequence_id"])
    partitions = set()
    for repeat, repeated in joined.groupby("repeat", sort=True):
        require(set(repeated["seed"]) == {SEEDS[repeat]}, "Unexpected seed.")
        require(set(repeated["outer_fold"]) == set(range(1, 6)), "Expected five outer folds.")
        test_ids = repeated.loc[repeated["outer_role"].eq("test"), "sequence_id"]
        require(not test_ids.duplicated().any() and set(test_ids) == expected_ids,
                "Each segment must be tested exactly once per repeat.")
        test_group_sets = set()
        for outer_fold, fold in repeated.groupby("outer_fold", sort=True):
            require(set(fold["outer_role"]) == {"train", "test"}, "Invalid outer roles.")
            train = fold.loc[fold["outer_role"].eq("train")]
            test = fold.loc[fold["outer_role"].eq("test")]
            check_partition(train, test, expected_ids)
            test_group_sets.add(frozenset(test["source_record_group"]))
            require(test["inner_fold"].isna().all(), "Outer test must not have inner assignments.")
            require(train["inner_fold"].notna().all() and set(train["inner_fold"]) == {1, 2, 3},
                    "Expected three inner assignments in outer training set.")
            rows.append(validate_targets(train, test, repeat, SEEDS[repeat], outer_fold))
            outer_train_ids = set(train["sequence_id"])
            for inner_fold in range(1, 4):
                inner_train = train.loc[train["inner_fold"].ne(inner_fold)]
                validation = train.loc[train["inner_fold"].eq(inner_fold)]
                check_partition(inner_train, validation, outer_train_ids)
                rows.append(validate_targets(inner_train, validation, repeat, SEEDS[repeat],
                                             outer_fold, inner_fold))
            print(f"Repeat {repeat}, outer fold {outer_fold}: outer + 3 inner checks passed.")
        partitions.add(frozenset(test_group_sets))
    require(len(partitions) == 3, "Outer partitions must differ between repetitions.")
    summary = pd.DataFrame(rows)
    require(summary["level"].value_counts().to_dict() == {"inner": 45, "outer": 15},
            "Expected 15 outer and 45 inner validations.")
    summary["inner_fold"] = summary["inner_fold"].astype("Int64")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=TARGETS_PATH)
    parser.add_argument("--folds", type=Path, default=FOLDS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    targets, joined = load_inputs(args.targets, args.folds)
    print(f"Loaded {len(targets)} targets and {len(joined)} fold assignments.")
    summary = validate_all_folds(targets, joined)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output, index=False)
    saved = pd.read_csv(args.output, dtype={"inner_fold": "Int64"})
    pd.testing.assert_frame_equal(saved, summary, check_dtype=False, rtol=0, atol=1e-10)
    print("\n--- OUTER FOLD SUMMARY ---")
    outer = summary.loc[summary["level"].eq("outer")]
    cols = ["repeat", "outer_fold", "train_n", "evaluation_n", "D_high_threshold",
            "bias_doctor1", "bias_doctor2", "bias_doctor3", "evaluation_high_rate",
            "evaluation_mean_D_SD", "evaluation_mean_D_adj"]
    print(outer[cols].round(6).to_string(index=False))
    print("\n15 outer + 45 inner validations passed.")
    print("Group overlap: 0 in every partition.")
    print("K0 label agreement and training-only invariance: 60/60.")
    print(f"Saved and verified: {args.output}")
    print("Stage 3 fold-target integration completed successfully.")


if __name__ == "__main__":
    main()
