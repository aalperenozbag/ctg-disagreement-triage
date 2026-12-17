"""Channel ablation regression tests for Random Forest."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import random_forest as rf
from src import channel_ablation as ab
from src import train


ROOT = Path(__file__).resolve().parents[1]

ROTATIONS = (
    ("A", "", "D_SD"),
    ("B", "doctor1", "D_B_doctor1"),
    ("B", "doctor2", "D_B_doctor2"),
    ("B", "doctor3", "D_B_doctor3"),
)

TEST_GRID = [
    {
        "n_estimators": 5,
        "max_depth": 3,
        "min_samples_leaf": 1,
    }
]


def make_synthetic_inputs(
    scenario="A",
    reader="",
    target="D_SD",
):

    rotation = ROTATIONS.index(
        (scenario, reader, target)
    )

    folds = pd.read_csv(
        ROOT / "results/folds.csv"
    )

    keys = (
        folds[
            ["sequence_id", "source_record_group"]
        ]
        .drop_duplicates()
        .sort_values("sequence_id")
        .reset_index(drop=True)
    )

    columns = ab.load_official_feature_columns()

    index = pd.Index(
        keys["sequence_id"],
        name="sequence_id",
    )

    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(
            size=(len(index), len(columns))
        ),
        index=index,
        columns=columns,
    )

    for column in columns[::10]:

        X.loc[index[::37], column] = np.nan

    X[columns[0]] = 1.0

    local_rng = np.random.default_rng(
        42 + rotation
    )

    if scenario == "B":

        X["known_reader_score"] = (
            local_rng.uniform(
                40, 95, len(index)
            )
        )

    y = pd.Series(
        np.abs(
            5.0
            + X[columns[1]].fillna(0).to_numpy()
            + local_rng.normal(
                0, 0.5, len(index)
            )
        ),
        index=index,
        name=target,
    )

    return X, y, folds


class RFAblationFixtureTests(unittest.TestCase):

    def test_official_fold_structure(self):

        X, y, folds = make_synthetic_inputs()

        keys = (
            folds[
                ["sequence_id", "source_record_group"]
            ]
            .drop_duplicates()
        )

        train.validate_folds(folds, keys)

        self.assertEqual(len(X), 3701)
        self.assertEqual(len(y), 3701)
        self.assertEqual(len(folds), 55515)

        self.assertEqual(
            keys["source_record_group"].nunique(),
            1357,
        )

        self.assertEqual(
            folds.groupby(
                ["repeat", "outer_fold"]
            ).ngroups,
            15,
        )

        heldout = folds.loc[
            folds["outer_role"].eq("test")
        ]

        self.assertEqual(len(heldout), 11103)

        self.assertFalse(
            heldout.duplicated(
                ["repeat", "sequence_id"]
            ).any()
        )

    def test_fixture_reproducibility(self):

        first = make_synthetic_inputs()
        second = make_synthetic_inputs()

        pd.testing.assert_frame_equal(
            first[0], second[0]
        )

        pd.testing.assert_series_equal(
            first[1], second[1]
        )

        pd.testing.assert_frame_equal(
            first[2], second[2]
        )

    def test_missing_and_constant_features(self):

        X, y, _ = make_synthetic_inputs()

        self.assertEqual(
            int(X.isna().sum().sum()),
            808,
        )

        self.assertTrue(
            X["fhr_mean"].eq(1.0).all()
        )

        self.assertFalse(
            np.isinf(X.to_numpy()).any()
        )

        self.assertTrue(
            np.isfinite(y.to_numpy()).all()
        )

        self.assertTrue(y.ge(0).all())

    def test_all_ablation_feature_counts(self):

        counts = {
            "fhr_only": 54,
            "fhr_ua": 84,
            "full": 90,
        }

        for scenario, reader, target in ROTATIONS:

            X, y, _ = make_synthetic_inputs(
                scenario, reader, target
            )

            for condition, count in counts.items():

                with self.subTest(
                    scenario=scenario,
                    reader=reader,
                    condition=condition,
                ):

                    selected = (
                        rf.prepare_rf_ablation_inputs(
                            X,
                            y,
                            ablation=condition,
                            scenario=scenario,
                            reader=reader,
                            target=target,
                        )
                    )

                    expected = count + int(
                        scenario == "B"
                    )

                    self.assertEqual(
                        selected.shape,
                        (3701, expected),
                    )

                    self.assertEqual(
                        list(selected.columns),
                        list(
                            ab.ablation_feature_columns(
                                condition,
                                scenario,
                            )
                        ),
                    )

                    self.assertTrue(
                        selected.index.equals(y.index)
                    )

    def test_known_reader_score_preservation(self):

        for scenario, reader, target in ROTATIONS[1:]:

            X, y, _ = make_synthetic_inputs(
                scenario, reader, target
            )

            for condition in ab.ABLATION_CHANNELS:

                with self.subTest(
                    reader=reader,
                    condition=condition,
                ):

                    selected = (
                        rf.prepare_rf_ablation_inputs(
                            X,
                            y,
                            ablation=condition,
                            scenario=scenario,
                            reader=reader,
                            target=target,
                        )
                    )

                    pd.testing.assert_series_equal(
                        selected["known_reader_score"],
                        X["known_reader_score"],
                    )

    def test_input_mutation_protection(self):

        for scenario, reader, target in ROTATIONS:

            X, y, folds = make_synthetic_inputs(
                scenario, reader, target
            )

            original_X = X.copy(deep=True)
            original_y = y.copy(deep=True)
            original_folds = folds.copy(deep=True)

            for condition in ab.ABLATION_CHANNELS:

                selected = (
                    rf.prepare_rf_ablation_inputs(
                        X,
                        y,
                        ablation=condition,
                        scenario=scenario,
                        reader=reader,
                        target=target,
                    )
                )

                selected.iloc[0, 0] = -999.0

                pd.testing.assert_frame_equal(
                    X, original_X
                )

                pd.testing.assert_series_equal(
                    y, original_y
                )

                pd.testing.assert_frame_equal(
                    folds, original_folds
                )

    def test_full_condition_legacy_equivalence(self):

        for scenario, reader, target in ROTATIONS:

            X, y, _ = make_synthetic_inputs(
                scenario, reader, target
            )

            legacy = rf.prepare_rf_ablation_inputs(
                X,
                y,
                scenario=scenario,
                reader=reader,
                target=target,
            )

            full = rf.prepare_rf_ablation_inputs(
                X,
                y,
                ablation="full",
                scenario=scenario,
                reader=reader,
                target=target,
            )

            self.assertIs(legacy, X)

            pd.testing.assert_frame_equal(
                legacy, full
            )

    def test_excluded_channel_invariance(self):

        for scenario, reader, target in ROTATIONS:

            X, y, _ = make_synthetic_inputs(
                scenario, reader, target
            )

            for condition in ("fhr_only", "fhr_ua"):

                with self.subTest(
                    scenario=scenario,
                    reader=reader,
                    condition=condition,
                ):

                    kwargs = {
                        "ablation": condition,
                        "scenario": scenario,
                        "reader": reader,
                        "target": target,
                    }

                    original = (
                        rf.prepare_rf_ablation_inputs(
                            X, y, **kwargs
                        )
                    )

                    changed = X.copy(deep=True)

                    excluded = [
                        column
                        for column in X.columns
                        if column not in original.columns
                    ]

                    self.assertTrue(excluded)

                    changed.loc[:, excluded] = 999.0

                    actual = (
                        rf.prepare_rf_ablation_inputs(
                            changed, y, **kwargs
                        )
                    )

                    pd.testing.assert_frame_equal(
                        original, actual
                    )


class RFAblationNestedCVTests(unittest.TestCase):

    def test_all_nested_cv_conditions(self):

        import json
        import tempfile

        from contextlib import redirect_stdout
        from io import StringIO
        from time import perf_counter
        from src import experiment_utils as eu

        total_predictions = 0
        total_checkpoints = 0
        completed = 0

        counts = {
            "fhr_only": 54,
            "fhr_ua": 84,
            "full": 90,
        }

        with tempfile.TemporaryDirectory(
            prefix="ctg_rf_ablation_regression_"
        ) as temporary:

            root = Path(temporary)

            for scenario, reader, target in ROTATIONS:

                X, y, folds = make_synthetic_inputs(
                    scenario, reader, target
                )

                original_X = X.copy(deep=True)
                original_y = y.copy(deep=True)
                original_folds = folds.copy(deep=True)

                for condition, count in counts.items():

                    with self.subTest(
                        scenario=scenario,
                        reader=reader,
                        condition=condition,
                    ):

                        start = perf_counter()

                        feature_count = count + int(
                            scenario == "B"
                        )

                        output = ab.ablation_output_path(
                            "RF",
                            condition,
                            scenario,
                            reader,
                            target,
                            output_root=root,
                        )

                        self.assertFalse(output.exists())

                        log = StringIO()

                        try:

                            with redirect_stdout(log):

                                rf.run_nested_cv(
                                    X,
                                    y,
                                    folds,
                                    threads=1,
                                    grid=TEST_GRID,
                                    output_path=output,
                                    resume=False,
                                    scenario=scenario,
                                    reader=reader,
                                    target=target,
                                    ablation=condition,
                                )

                        except Exception:

                            print(log.getvalue())
                            raise

                        manifest = json.loads(
                            (output / "run.json").read_text()
                        )

                        self.assertEqual(
                            manifest["status"],
                            "completed",
                        )

                        settings = manifest["settings"]

                        self.assertEqual(
                            settings["ablation"],
                            condition,
                        )

                        self.assertEqual(
                            settings["feature_count"],
                            feature_count,
                        )

                        columns = list(
                            ab.ablation_feature_columns(
                                condition,
                                scenario,
                            )
                        )

                        self.assertEqual(
                            settings["feature_columns"],
                            columns,
                        )

                        predictions = pd.read_csv(
                            output / "predictions.csv.gz"
                        )

                        metrics = pd.read_csv(
                            output / "fold_metrics.csv"
                        )

                        search = pd.read_csv(
                            output / "parameter_search.csv"
                        )

                        importance = pd.read_csv(
                            output / "feature_importance.csv"
                        )

                        self.assertEqual(
                            len(predictions), 11103
                        )

                        self.assertEqual(len(metrics), 15)
                        self.assertEqual(len(search), 15)

                        self.assertFalse(
                            predictions.duplicated(
                                ["repeat", "sequence_id"]
                            ).any()
                        )

                        self.assertTrue(
                            predictions["scenario"]
                            .eq(scenario).all()
                        )

                        self.assertTrue(
                            predictions["reader"]
                            .fillna("").eq(reader).all()
                        )

                        self.assertTrue(
                            predictions["target"]
                            .eq(target).all()
                        )

                        self.assertTrue(
                            predictions["model"]
                            .eq("RF").all()
                        )

                        self.assertTrue(
                            np.isfinite(
                                predictions["y_pred"]
                                .to_numpy()
                            ).all()
                        )

                        keys = [
                            "repeat",
                            "outer_fold",
                            "sequence_id",
                            "source_record_group",
                        ]

                        heldout = folds.loc[
                            folds["outer_role"].eq("test"),
                            keys,
                        ]

                        pd.testing.assert_frame_equal(
                            predictions[keys]
                            .sort_values(keys)
                            .reset_index(drop=True),
                            heldout
                            .sort_values(keys)
                            .reset_index(drop=True),
                        )

                        np.testing.assert_allclose(
                            predictions["y_true"].to_numpy(),
                            y.loc[
                                predictions["sequence_id"]
                            ].to_numpy(),
                            atol=1e-10,
                            rtol=1e-10,
                        )

                        expected_features = (
                            set(columns) - {"fhr_mean"}
                        )

                        self.assertEqual(
                            len(importance),
                            15 * (feature_count - 1),
                        )

                        for _, group in importance.groupby(
                            ["repeat", "outer_fold"]
                        ):

                            self.assertEqual(
                                set(group["feature"]),
                                expected_features,
                            )

                            self.assertFalse(
                                group["feature"]
                                .duplicated().any()
                            )

                        self.assertTrue(
                            np.isfinite(
                                importance["importance"]
                                .to_numpy()
                            ).all()
                        )

                        identity = (
                            rf.rf_checkpoint_identity(
                                manifest
                            )
                        )

                        for repeat in range(1, 4):

                            for outer_fold in range(1, 6):

                                rf.validate_rf_checkpoint_identity(
                                    output,
                                    repeat,
                                    outer_fold,
                                    identity,
                                )

                                checkpoint = (
                                    eu.load_fold_checkpoint(
                                        output,
                                        repeat,
                                        outer_fold,
                                    )
                                )

                                self.assertIsNotNone(
                                    checkpoint
                                )

                                total_checkpoints += 1

                        pd.testing.assert_frame_equal(
                            X, original_X
                        )

                        pd.testing.assert_series_equal(
                            y, original_y
                        )

                        pd.testing.assert_frame_equal(
                            folds, original_folds
                        )

                        total_predictions += len(
                            predictions
                        )

                        completed += 1

                        print(
                            scenario,
                            reader or "(none)",
                            condition,
                            "| Features:", feature_count,
                            "| Predictions:", len(predictions),
                            "| Checkpoints: 15/15",
                            "| Seconds:",
                            round(perf_counter() - start, 3),
                            "| PASS",
                            flush=True,
                        )

        self.assertFalse(root.exists())

        self.assertEqual(completed, 12)
        self.assertEqual(total_predictions, 133236)
        self.assertEqual(total_checkpoints, 180)

        print("\n===== NESTED CV SUMMARY =====")
        print("Experiments: 12/12 PASS")
        print("Predictions:", total_predictions)
        print("Checkpoints:", total_checkpoints)
        print("Temporary directory cleanup: PASS")
        print("Synthetic model training: YES")
        print("Real ablation training: NO")


class RFAblationResumeTests(unittest.TestCase):

    def test_resume_result_equivalence(self):

        import hashlib
        import json
        import shutil
        import tempfile

        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from src import experiment_utils as eu

        cases = (
            ("A", "", "D_SD", "fhr_only"),
            ("B", "doctor1", "D_B_doctor1", "fhr_ua"),
            ("B", "doctor2", "D_B_doctor2", "full"),
            ("B", "doctor3", "D_B_doctor3", "fhr_only"),
        )

        tables = (
            "predictions.csv.gz",
            "fold_metrics.csv",
            "model_settings.csv",
            "parameter_search.csv",
            "feature_importance.csv",
            "model_summary.csv",
        )

        timing_columns = {
            "fit_predict_seconds",
            "adapter_seconds",
        }

        def read_tables(output):

            return {
                name: pd.read_csv(output / name)
                for name in tables
            }

        def marker_hashes(output):

            result = {}

            for repeat in range(1, 4):

                for outer_fold in range(1, 6):

                    marker = (
                        eu.fold_directory(
                            output,
                            repeat,
                            outer_fold,
                        )
                        / "completed.json"
                    )

                    if marker.exists():

                        result[(repeat, outer_fold)] = (
                            hashlib.sha256(
                                marker.read_bytes()
                            ).hexdigest()
                        )

            return result

        completed = 0
        compared_tables = 0
        compared_predictions = 0

        with tempfile.TemporaryDirectory(
            prefix="ctg_rf_resume_regression_"
        ) as temporary:

            root = Path(temporary)

            for scenario, reader, target, condition in cases:

                with self.subTest(
                    scenario=scenario,
                    reader=reader,
                    condition=condition,
                ):

                    X, y, folds = make_synthetic_inputs(
                        scenario, reader, target
                    )

                    output = ab.ablation_output_path(
                        "RF",
                        condition,
                        scenario,
                        reader,
                        target,
                        output_root=root,
                    )

                    kwargs = {
                        "threads": 1,
                        "grid": TEST_GRID,
                        "output_path": output,
                        "scenario": scenario,
                        "reader": reader,
                        "target": target,
                        "ablation": condition,
                    }

                    with redirect_stdout(StringIO()):

                        rf.run_nested_cv(
                            X, y, folds,
                            resume=False,
                            **kwargs,
                        )

                    baseline = read_tables(output)

                    manifest_path = output / "run.json"

                    manifest = json.loads(
                        manifest_path.read_text()
                    )

                    self.assertEqual(
                        manifest["status"],
                        "completed",
                    )

                    identity = rf.rf_checkpoint_identity(
                        manifest
                    )

                    original_markers = marker_hashes(
                        output
                    )

                    self.assertEqual(
                        len(original_markers), 15
                    )

                    missing_fold = eu.fold_directory(
                        output, 3, 5
                    )

                    self.assertTrue(
                        missing_fold.resolve()
                        .is_relative_to(root.resolve())
                    )

                    shutil.rmtree(missing_fold)

                    remaining = marker_hashes(output)

                    self.assertEqual(len(remaining), 14)

                    manifest["status"] = "running"
                    manifest["completed_folds"] = 14

                    eu.atomic_write_json(
                        manifest_path,
                        manifest,
                    )

                    with patch.object(
                        rf,
                        "tune_model",
                        wraps=rf.tune_model,
                    ) as tuning:

                        with redirect_stdout(StringIO()):

                            rf.run_nested_cv(
                                X, y, folds,
                                resume=True,
                                **kwargs,
                            )

                        self.assertEqual(
                            tuning.call_count, 1
                        )

                    resumed = read_tables(output)

                    for name in tables:

                        before = baseline[name]
                        after = resumed[name]

                        excluded = [
                            column
                            for column in before.columns
                            if column in timing_columns
                        ]

                        pd.testing.assert_frame_equal(
                            before.drop(columns=excluded),
                            after.drop(columns=excluded),
                            check_exact=False,
                            atol=1e-10,
                            rtol=1e-10,
                        )

                        compared_tables += 1

                    final_markers = marker_hashes(output)

                    self.assertEqual(
                        len(final_markers), 15
                    )

                    for key, checksum in remaining.items():

                        self.assertEqual(
                            final_markers[key],
                            checksum,
                        )

                    final_manifest = json.loads(
                        manifest_path.read_text()
                    )

                    self.assertEqual(
                        final_manifest["status"],
                        "completed",
                    )

                    self.assertEqual(
                        rf.rf_checkpoint_identity(
                            final_manifest
                        ),
                        identity,
                    )

                    for repeat in range(1, 4):

                        for outer_fold in range(1, 6):

                            rf.validate_rf_checkpoint_identity(
                                output,
                                repeat,
                                outer_fold,
                                identity,
                            )

                            self.assertIsNotNone(
                                eu.load_fold_checkpoint(
                                    output,
                                    repeat,
                                    outer_fold,
                                )
                            )

                    print(
                        "\nManifest input entries:",
                        list(final_manifest["inputs"]),
                    )

                    print(
                        "Ablation source references:",
                        [
                            key
                            for key, value
                            in final_manifest["inputs"].items()
                            if "channel_ablation.py"
                            in str((key, value))
                        ],
                    )

                    compared_predictions += len(
                        resumed["predictions.csv.gz"]
                    )

                    completed += 1

                    print(
                        scenario,
                        reader or "(none)",
                        condition,
                        "| Tables: 6/6",
                        "| Preserved: 14/14",
                        "| Recomputed folds: 1",
                        "| PASS",
                        flush=True,
                    )

        self.assertFalse(root.exists())

        self.assertEqual(completed, 4)
        self.assertEqual(compared_tables, 24)
        self.assertEqual(compared_predictions, 44412)

        print("\n===== RESUME REGRESSION SUMMARY =====")
        print("Experiments: 4/4 PASS")
        print("Equivalent tables: 24/24 PASS")
        print("Equivalent predictions:", compared_predictions)
        print("Preserved checkpoints: 56/56 PASS")
        print("Recomputed folds: 4/4 PASS")
        print("Temporary directory cleanup: PASS")
        print("Real ablation training: NO")




class RFAblationCheckpointIsolationTests(unittest.TestCase):

    def test_foreign_checkpoint_identity_rejection(self):

        import hashlib
        import tempfile

        from src import experiment_utils as eu

        labels = (
            "legacy",
            "fhr_only",
            "fhr_ua",
            "full",
        )

        identities = {
            label: (
                None
                if label == "legacy"
                else hashlib.sha256(
                    f"rf-{label}-test".encode()
                ).hexdigest()
            )
            for label in labels
        }

        tables = {
            "predictions.csv": pd.DataFrame({
                "sequence_id": [1, 2],
                "y_pred": [2.5, 3.5],
            }),
        }

        rejected = 0

        with tempfile.TemporaryDirectory(
            prefix="ctg_rf_identity_regression_"
        ) as tmp:

            root = Path(tmp)

            for source in labels:

                output = root / source

                identity = identities[source]

                if identity is None:

                    eu.save_fold_checkpoint(
                        output, 1, 1, tables
                    )

                else:

                    rf.save_rf_ablation_checkpoint(
                        output, 1, 1, tables, identity
                    )

                rf.validate_rf_checkpoint_identity(
                    output, 1, 1, identity
                )

                for destination in labels:

                    if source == destination:
                        continue

                    with self.subTest(
                        source=source,
                        destination=destination,
                    ):

                        with self.assertRaisesRegex(
                            ValueError,
                            "checkpoint experiment identity mismatch",
                        ):

                            rf.validate_rf_checkpoint_identity(
                                output,
                                1,
                                1,
                                identities[destination],
                            )

                        rejected += 1

        self.assertFalse(root.exists())
        self.assertEqual(rejected, 12)

        print(
            "RF foreign identities: 12/12 rejected",
            flush=True,
        )



if __name__ == "__main__":
    unittest.main()
