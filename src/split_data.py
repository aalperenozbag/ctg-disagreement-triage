"""Generate reproducible nested folds grouped by source recording."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold

if __package__:
    from .check_dataset import DEFAULT_PATH
else:
    from check_dataset import DEFAULT_PATH


ROOT = Path(__file__).resolve().parents[1]
FOLDS_PATH = ROOT / "results" / "folds.csv"
KEYS = ["sequence_id", "source_record_group"]
SEED = 42
REPEAT_SEEDS = (SEED, SEED + 1, SEED + 2)
OUTER_FOLDS = 5
INNER_FOLDS = 3


def validate_folds(folds: pd.DataFrame, segments: pd.DataFrame) -> None:
    """Check coverage, group separation, and distinct outer partitions."""
    partitions = set()
    expected_keys = set(segments[KEYS].itertuples(index=False, name=None))
    if set(folds["repeat"]) != set(range(1, len(REPEAT_SEEDS) + 1)):
        raise ValueError("Unexpected repetition numbers")

    for repeat, repeated in folds.groupby("repeat"):
        if set(repeated["seed"]) != {REPEAT_SEEDS[repeat - 1]}:
            raise ValueError(f"Unexpected seed in repeat {repeat}")
        if set(repeated["outer_fold"]) != set(range(1, OUTER_FOLDS + 1)):
            raise ValueError(f"Unexpected outer folds in repeat {repeat}")
        test_assignments = repeated.loc[repeated["outer_role"].eq("test"), "sequence_id"]
        if test_assignments.duplicated().any() or set(test_assignments) != set(segments["sequence_id"]):
            raise ValueError(f"Each segment must be tested once in repeat {repeat}")

        outer_groups = set()
        for outer_fold, fold in repeated.groupby("outer_fold"):
            keys = set(fold[KEYS].itertuples(index=False, name=None))
            if len(fold) != len(segments) or keys != expected_keys:
                raise ValueError(f"Unexpected segment coverage in repeat {repeat}, fold {outer_fold}")
            if set(fold["outer_role"]) != {"train", "test"}:
                raise ValueError("Each outer fold must have train and test rows")
            train = fold.loc[fold["outer_role"].eq("train")]
            test = fold.loc[fold["outer_role"].eq("test")]
            test_groups = frozenset(test["source_record_group"])
            assert test_groups.isdisjoint(train["source_record_group"]), "Outer group overlap"
            outer_groups.add(test_groups)

            if test["inner_fold"].notna().any():
                raise ValueError("Outer test segments cannot have an inner assignment")
            if train["inner_fold"].isna().any() or set(train["inner_fold"]) != set(range(1, INNER_FOLDS + 1)):
                raise ValueError("Unexpected inner fold assignments")
            for inner_fold in range(1, INNER_FOLDS + 1):
                inner_validation = train["inner_fold"].eq(inner_fold)
                training_groups = set(train.loc[~inner_validation, "source_record_group"])
                assert training_groups.isdisjoint(
                    train.loc[inner_validation, "source_record_group"]
                ), "Inner group overlap"
        partitions.add(frozenset(outer_groups))

    if len(partitions) != len(REPEAT_SEEDS):
        raise ValueError("Outer partitions must differ across repetitions")


def build_folds(segments: pd.DataFrame) -> pd.DataFrame:
    segments = segments.sort_values("sequence_id", ignore_index=True)
    if segments[KEYS].isna().any().any() or segments["sequence_id"].duplicated().any():
        raise ValueError("Workbook must have unique segment IDs and complete group IDs")

    assignments = []
    for repeat, seed in enumerate(REPEAT_SEEDS, start=1):
        outer = GroupKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=seed)
        for outer_fold, (train, test) in enumerate(outer.split(segments, groups=segments[KEYS[1]]), start=1):
            fold = segments.assign(repeat=repeat, seed=seed, outer_fold=outer_fold, outer_role="train")
            fold.loc[test, "outer_role"] = "test"
            fold["inner_fold"] = pd.array([pd.NA] * len(fold), dtype="Int64")
            outer_train = segments.iloc[train]
            inner = GroupKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed)
            for inner_fold, (_, validation) in enumerate(
                inner.split(outer_train, groups=outer_train[KEYS[1]]), start=1
            ):
                fold.loc[train[validation], "inner_fold"] = inner_fold
            assignments.append(fold)

    folds = pd.concat(assignments, ignore_index=True)
    validate_folds(folds, segments)
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--output", type=Path, default=FOLDS_PATH)
    args = parser.parse_args()
    segments = pd.read_excel(args.workbook, usecols=KEYS)
    folds = build_folds(segments)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output, index=False, lineterminator="\n")
    print(f"Saved {len(folds):,} assignments across {len(REPEAT_SEEDS)} distinct repetitions to {args.output}")


if __name__ == "__main__":
    main()
