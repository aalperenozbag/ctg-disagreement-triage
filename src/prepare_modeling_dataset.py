"""Stage 7: Shared modeling input preparation."""

import hashlib
import json

import numpy as np
import pandas as pd

if __package__:
    from .feasibility import load_inputs
    from .split_data import ROOT, DEFAULT_PATH, FOLDS_PATH
else:
    from feasibility import load_inputs
    from split_data import ROOT, DEFAULT_PATH, FOLDS_PATH


FEATURES_PATH = ROOT / "data/processed/features.csv"
TARGETS_PATH = ROOT / "results/targets.csv"
CONFIG_PATH = ROOT / "config/feasibility.json"
MANIFEST_PATH = ROOT / "results/stage-6/run.json"

TARGET = "D_SD"


def verify_input_hashes():

    manifest = json.loads(MANIFEST_PATH.read_text())

    paths = {
        "workbook": DEFAULT_PATH,
        "folds": FOLDS_PATH,
        "targets": TARGETS_PATH,
        "features": FEATURES_PATH,
        "config": CONFIG_PATH,
    }

    print("\n--- INPUT CHECKSUM VALIDATION ---")

    for name, path in paths.items():

        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()

        expected = manifest["hashes"][name]

        if actual != expected and path.suffix.lower() in {".csv", ".json"}:
            lf = raw.replace(b"\r\n", b"\n")
            crlf = lf.replace(b"\n", b"\r\n")

            if any(
                hashlib.sha256(content).hexdigest() == expected
                for content in (lf, crlf)
            ):
                print(f"{name}: PASS (line-ending equivalent)")
                continue

        if actual != expected:
            raise ValueError(
                f"{name}: checksum mismatch"
            )

        print(f"{name}: PASS")


def load_modeling_inputs():

    config = json.loads(CONFIG_PATH.read_text())

    folds, targets, X = load_inputs(
        DEFAULT_PATH,
        FOLDS_PATH,
        TARGETS_PATH,
        FEATURES_PATH,
        config,
    )

    y = targets[TARGET].astype(float)

    assert X.shape == (3701, 90)
    assert y.shape == (3701,)
    assert X.index.equals(y.index)
    assert X.index.is_unique
    assert np.isfinite(y.to_numpy()).all()
    assert not np.isinf(X.to_numpy()).any()

    forbidden = set(targets.columns) | set(folds.columns)

    assert not set(X.columns) & forbidden
    assert not any(
        c.startswith("doctor") for c in X.columns
    )

    return X, y, folds


def get_outer_fold(folds, repeat, outer_fold):

    fold = folds.loc[
        folds["repeat"].eq(repeat)
        & folds["outer_fold"].eq(outer_fold)
    ]

    train = fold.loc[
        fold["outer_role"].eq("train")
    ].set_index("sequence_id")

    test = fold.loc[
        fold["outer_role"].eq("test")
    ].set_index("sequence_id")

    assert not train.empty
    assert not test.empty

    assert set(train.index).isdisjoint(test.index)

    assert set(train["source_record_group"]).isdisjoint(
        test["source_record_group"]
    )

    return train, test


def get_inner_fold(outer_train, inner_fold):

    assert inner_fold in (1, 2, 3)

    mask = outer_train["inner_fold"].eq(inner_fold)

    train = outer_train.loc[~mask]
    validation = outer_train.loc[mask]

    assert not train.empty
    assert not validation.empty

    assert set(train.index).isdisjoint(validation.index)

    assert set(train["source_record_group"]).isdisjoint(
        validation["source_record_group"]
    )

    return train, validation


def main():

    verify_input_hashes()

    X, y, folds = load_modeling_inputs()

    print("\n--- MODELING INPUTS ---")
    print("Feature matrix:", X.shape)
    print("Target vector:", y.shape)
    print("Fold table:", folds.shape)
    print("Source groups:", folds.source_record_group.nunique())
    print("Missing values:", X.isna().sum().sum())

    print("\n--- CONSTANT FEATURE CANDIDATES ---")

    for column in X.columns[X.nunique(dropna=True) <= 1]:
        print(column)

    print("\n--- TARGET SUMMARY ---")
    print(y.describe())

    outer_count = 0
    inner_count = 0

    print("\n--- NESTED FOLD VALIDATION ---")

    for repeat in (1, 2, 3):

        for outer_fold in (1, 2, 3, 4, 5):

            train, test = get_outer_fold(
                folds, repeat, outer_fold
            )

            outer_count += 1

            for inner_fold in (1, 2, 3):

                inner_train, inner_val = get_inner_fold(
                    train, inner_fold
                )

                assert set(inner_train.index).isdisjoint(
                    test.index
                )

                assert set(inner_val.index).isdisjoint(
                    test.index
                )

                assert set(
                    inner_train["source_record_group"]
                ).isdisjoint(test["source_record_group"])

                assert set(
                    inner_val["source_record_group"]
                ).isdisjoint(test["source_record_group"])

                inner_count += 1

            print(
                f"Repeat {repeat}, Outer {outer_fold}: "
                f"train={len(train)}, "
                f"test={len(test)} - PASS"
            )

    assert outer_count == 15
    assert inner_count == 45

    print("\n--- FINAL MODELING VALIDATION ---")
    print("Feature-target alignment: PASS")
    print("Signal-only feature selection: PASS")
    print("Outer folds checked:", outer_count)
    print("Inner folds checked:", inner_count)
    print("Group leakage: 0")
    print("Preprocessing fitted: NO")
    print("Model training performed: NO")
    print("MODELING INPUT VALIDATION: PASS")


if __name__ == "__main__":
    main()
