"""Prepare and validate Scenario B inputs using the shared Stage 7 API."""

import numpy as np
import pandas as pd

from src.stage7_xgb import (
    load_modeling_inputs,
    rotation,
    verify_input_hashes,
    TARGETS_PATH,
)

READERS = ("doctor1", "doctor2", "doctor3")
KNOWN_SCORE = "known_reader_score"


def load_scenario_b_inputs(reader):

    if reader not in READERS:
        raise ValueError(f"Invalid reader: {reader}")

    # Load the reviewed signal-only feature matrix.
    signals, _, folds = load_modeling_inputs()

    # Load the complete official target table.
    targets = pd.read_csv(TARGETS_PATH)

    assert len(targets) == 3701
    assert targets["sequence_id"].is_unique

    indexed_targets = targets.set_index("sequence_id")

    assert signals.shape == (3701, 90)
    assert signals.index.is_unique
    assert set(signals.index) == set(indexed_targets.index)

    # Use the shared Scenario B rotation function.
    X, target_name, calculated_y = rotation(
        signals,
        indexed_targets,
        reader,
    )

    expected_target = f"D_B_{reader}"

    assert target_name == expected_target

    # Read the official disagreement target.
    y = indexed_targets.loc[
        signals.index, target_name
    ].astype(float)

    y.name = target_name

    # Independently verify the official target.
    np.testing.assert_allclose(
        y.to_numpy(),
        calculated_y.to_numpy(),
        rtol=1e-9,
        atol=1e-9,
    )

    # Use a consistent feature name across rotations.
    X = X.rename(
        columns={reader: KNOWN_SCORE}
    )

    # Validate the feature matrix.
    assert X.shape == (3701, 91)
    assert X.columns.is_unique
    assert X.index.equals(y.index)
    assert X.index.equals(signals.index)

    assert list(X.columns) == [
        *signals.columns,
        KNOWN_SCORE,
    ]

    pd.testing.assert_frame_equal(
        X[signals.columns],
        signals,
    )

    # Verify the known reader score.
    np.testing.assert_allclose(
        X[KNOWN_SCORE].to_numpy(),
        indexed_targets.loc[
            signals.index, reader
        ].to_numpy(),
        rtol=0,
        atol=0,
    )

    # Prevent target and unknown-reader leakage.
    forbidden = (
        set(targets.columns)
        | set(folds.columns)
    )

    assert not set(X.columns) & forbidden

    assert not any(
        c.startswith("doctor")
        for c in X.columns
    )

    assert not any(
        c.startswith("D_")
        for c in X.columns
    )

    assert np.isfinite(y.to_numpy()).all()
    assert (y >= 0).all()

    assert np.isfinite(
        X[KNOWN_SCORE].to_numpy()
    ).all()

    assert not np.isinf(X.to_numpy()).any()

    return X, y, folds


def main():

    verify_input_hashes()

    print("\n===== SCENARIO B INPUT VALIDATION =====")

    reference_folds = None
    reference_signals = None

    for reader in READERS:

        X, y, folds = load_scenario_b_inputs(reader)

        signals = X.drop(columns=KNOWN_SCORE)

        if reference_folds is None:

            reference_folds = folds.copy()
            reference_signals = signals.copy()

        else:

            pd.testing.assert_frame_equal(
                reference_folds,
                folds,
            )

            pd.testing.assert_frame_equal(
                reference_signals,
                signals,
            )

        print(f"\n===== {reader.upper()} =====")

        print("Target:", y.name)
        print("Feature matrix:", X.shape)
        print("Target vector:", y.shape)
        print("Fold table:", folds.shape)

        print("Known score:", KNOWN_SCORE)

        print(
            "Known score mean:",
            round(X[KNOWN_SCORE].mean(), 6),
        )

        print(
            "Mean disagreement:",
            round(y.mean(), 6),
        )

        print(
            "Target range:",
            round(y.min(), 6),
            round(y.max(), 6),
        )

        print(
            "Missing signal feature values:",
            signals.isna().sum().sum(),
        )

        print("Official target verification: PASS")
        print("Known reader score verification: PASS")
        print("Feature-target alignment: PASS")
        print("Original signal preservation: PASS")
        print("Forbidden column check: PASS")
        print("Reader rotation: PASS")

    print("\n===== FINAL SCENARIO B VALIDATION =====")

    print("Reader rotations: 3/3")
    print("Signal features: 90")
    print("Known reader features: 1")
    print("Total RF input features: 91")
    print("Identical signals across readers: PASS")
    print("Identical folds across readers: PASS")
    print("Preprocessing fitted: NO")
    print("Model training performed: NO")
    print("SCENARIO B INPUT VALIDATION: PASS")


if __name__ == "__main__":
    main()
