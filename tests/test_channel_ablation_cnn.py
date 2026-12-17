"""Channel ablation regression tests for CNN."""

import hashlib
import io
import json
import shutil
import tempfile
import unittest

from pathlib import Path
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src import cnn, cnn_data
from src import channel_ablation as ab
from src import experiment_utils as eu
from src.split_data import KEYS, build_folds


ROTATIONS = (
    ("A", "", "D_SD"),
    ("B", "doctor1", "D_B_doctor1"),
    ("B", "doctor2", "D_B_doctor2"),
    ("B", "doctor3", "D_B_doctor3"),
)

CONDITIONS = (
    "fhr_only",
    "fhr_ua",
    "full",
)

MASKS = {
    "fhr_only": (1, 0, 0),
    "fhr_ua": (1, 1, 0),
    "full": (1, 1, 1),
}

RESUME_CASES = (
    (*ROTATIONS[0], "fhr_only"),
    (*ROTATIONS[1], "fhr_ua"),
    (*ROTATIONS[2], "full"),
    (*ROTATIONS[3], "fhr_only"),
)

TABLE_KEYS = (
    "predictions",
    "metrics",
    "settings",
    "history",
    "normalization",
    "inner_validation",
)

TIMING_COLUMNS = {
    "seconds",
    "fit_predict_seconds",
    "adapter_seconds",
}


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def make_synthetic_inputs(
    scenario="A",
    reader="",
    target="D_SD",
):

    rotation = ROTATIONS.index(
        (scenario, reader, target)
    )

    n = 24

    metadata = pd.DataFrame({
        "sequence_id": np.arange(1, n + 1),
        "source_record_group": np.repeat(
            np.arange(1, 13), 2
        ),
    })

    folds = build_folds(metadata[KEYS])

    sequence_ids = pd.Index(
        metadata["sequence_id"].to_numpy(),
        name="sequence_id",
    )

    rng = np.random.default_rng(42)

    raw = np.empty(
        (n, 3, 1024),
        dtype=np.float32,
    )

    raw[:, 0, :] = rng.normal(
        140, 12, size=(n, 1024)
    )

    raw[:, 1, :] = rng.normal(
        25, 8, size=(n, 1024)
    )

    raw[:, 2, :] = 60

    raw[::3, 0, 100:120] = np.nan
    raw[::4, 1, 200:230] = np.nan
    raw[:, 2, :800] = np.nan

    local_rng = np.random.default_rng(
        42 + rotation
    )

    y = pd.Series(
        local_rng.uniform(2, 20, n),
        index=sequence_ids.copy(),
        name=target,
    )

    inputs = (
        raw,
        sequence_ids,
        y,
        folds,
    )

    if scenario == "B":

        scores = pd.Series(
            local_rng.uniform(40, 95, n),
            index=y.index.copy(),
            name="known_reader_score",
        )

        inputs += (scores,)

    return inputs


def output_path(root, scenario, reader, target, condition):

    if condition is None:
        return root / "legacy"

    _, expected = cnn.cnn_ablation_contract(
        condition, scenario, reader, target
    )

    return root / expected.name


def run_case(
    inputs,
    scenario,
    reader,
    target,
    condition,
    output,
    resume=False,
):

    log = io.StringIO()

    try:

        with redirect_stdout(log):

            return cnn.run_nested_cv(
                epochs=1,
                threads=1,
                device_name="cpu",
                synthetic_inputs=inputs,
                output_path=output,
                scenario=scenario,
                reader=reader,
                target=target,
                ablation=condition,
                resume=resume,
            )

    except Exception:

        print(log.getvalue()[-8000:])
        raise


def compare_results(first, second):

    for key in TABLE_KEYS:

        a = first[key].copy()
        b = second[key].copy()

        assert list(a.columns) == list(b.columns)

        excluded = [
            c for c in a.columns
            if c in TIMING_COLUMNS
        ]

        for frame in (a, b):

            for column in excluded:

                values = pd.to_numeric(
                    frame[column],
                    errors="raise",
                )

                assert np.isfinite(values).all()
                assert (values >= 0).all()

            if "reader" in frame.columns:

                frame["reader"] = (
                    frame["reader"].fillna("")
                )

        pd.testing.assert_frame_equal(
            a.drop(columns=excluded)
            .reset_index(drop=True),
            b.drop(columns=excluded)
            .reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            atol=1e-10,
            rtol=1e-10,
        )


def marker_hashes(output):

    return {
        str(path.relative_to(output)): sha256(path)
        for path in (
            output / "checkpoints"
        ).rglob("completed.json")
    }


class CNNAblationFixtureTests(unittest.TestCase):

    def test_fixture_structure(self):

        raw, ids, y, folds = make_synthetic_inputs()

        self.assertEqual(raw.shape, (24, 3, 1024))
        self.assertIsInstance(ids, pd.Index)
        self.assertEqual(len(y), 24)
        self.assertEqual(len(folds), 360)

        self.assertEqual(
            folds["source_record_group"].nunique(),
            12,
        )

        self.assertEqual(
            folds.groupby(
                ["repeat", "outer_fold"]
            ).ngroups,
            15,
        )

        self.assertTrue(
            ids.equals(y.index)
        )

    def test_train_only_normalization(self):

        raw = make_synthetic_inputs()[0]

        train = raw[:16].copy()
        test = raw[16:].copy()

        normalizer = cnn_data.CTGNormalizer()

        normalized_train = (
            normalizer.fit_transform(train)
        )

        settings_before = normalizer.settings()

        for channel in range(2):

            values = train[:, channel, :]
            valid = values[np.isfinite(values)]

            self.assertAlmostEqual(
                float(normalizer.means[channel]),
                float(np.mean(valid, dtype=np.float64)),
                places=4,
            )

            self.assertAlmostEqual(
                float(normalizer.stds[channel]),
                float(np.std(valid, dtype=np.float64)),
                places=5,
            )

            missing = np.isnan(values)

            self.assertTrue(
                np.all(
                    normalized_train[:, channel, :]
                    [missing] == 0
                )
            )

        test[:, :2, :] += 1000

        normalized_test = normalizer.transform(test)

        self.assertEqual(
            settings_before,
            normalizer.settings(),
        )

        self.assertTrue(
            np.isfinite(normalized_test).all()
        )

    def test_afm_availability_representation(self):

        raw = make_synthetic_inputs()[0]

        normalizer = cnn_data.CTGNormalizer()

        actual = normalizer.fit_transform(raw)

        expected = np.isfinite(
            raw[:, 2, :]
        ).astype(np.float32)

        np.testing.assert_array_equal(
            actual[:, 2, :],
            expected,
        )

        changed = raw.copy()

        available = np.isfinite(
            changed[:, 2, :]
        )

        changed[:, 2, :][available] = 999

        transformed = normalizer.transform(changed)

        np.testing.assert_array_equal(
            actual,
            transformed,
        )

    def test_all_channel_masks(self):

        raw = make_synthetic_inputs()[0]

        X = (
            cnn_data.CTGNormalizer()
            .fit_transform(raw)
        )

        original = X.copy()

        for condition, mask in MASKS.items():

            with self.subTest(condition=condition):

                actual = (
                    cnn.prepare_cnn_ablation_signals(
                        X, condition
                    )
                )

                self.assertEqual(
                    actual.shape,
                    X.shape,
                )

                for channel, active in enumerate(mask):

                    expected = (
                        X[:, channel, :]
                        if active
                        else np.zeros_like(
                            X[:, channel, :]
                        )
                    )

                    np.testing.assert_array_equal(
                        actual[:, channel, :],
                        expected,
                    )

                self.assertFalse(
                    np.shares_memory(actual, X)
                )

                np.testing.assert_array_equal(
                    X, original
                )

    def test_excluded_channel_invariance(self):

        raw = make_synthetic_inputs()[0]

        X = (
            cnn_data.CTGNormalizer()
            .fit_transform(raw)
        )

        for condition in ("fhr_only", "fhr_ua"):

            with self.subTest(condition=condition):

                changed = X.copy()

                for channel, active in enumerate(
                    MASKS[condition]
                ):

                    if not active:

                        changed[:, channel, :] = (
                            1 - changed[:, channel, :]
                            if channel == 2
                            else 999
                        )

                first = (
                    cnn.prepare_cnn_ablation_signals(
                        X, condition
                    )
                )

                second = (
                    cnn.prepare_cnn_ablation_signals(
                        changed, condition
                    )
                )

                np.testing.assert_array_equal(
                    first, second
                )

    def test_full_legacy_signal_equivalence(self):

        raw = make_synthetic_inputs()[0]

        X = (
            cnn_data.CTGNormalizer()
            .fit_transform(raw)
        )

        legacy = cnn.prepare_cnn_ablation_signals(X)

        full = cnn.prepare_cnn_ablation_signals(
            X, "full"
        )

        self.assertIs(legacy, X)

        np.testing.assert_array_equal(
            legacy, full
        )

    def test_experiment_contracts(self):

        identities = set()

        for scenario, reader, target in ROTATIONS:

            for condition in CONDITIONS:

                settings, path = (
                    cnn.cnn_ablation_contract(
                        condition,
                        scenario,
                        reader,
                        target,
                    )
                )

                self.assertEqual(
                    settings["ablation"],
                    condition,
                )

                self.assertEqual(
                    tuple(settings["channel_mask"]),
                    MASKS[condition],
                )

                self.assertEqual(
                    settings["known_reader_score"],
                    scenario == "B",
                )

                self.assertEqual(
                    settings["masking_stage"],
                    "post_normalization",
                )

                identities.add(path.name)

        self.assertEqual(len(identities), 12)


class CNNAblationNestedCVTests(unittest.TestCase):

    def test_all_nested_cv_conditions(self):

        completed = 0
        total_predictions = 0
        total_checkpoints = 0

        with tempfile.TemporaryDirectory(
            prefix="ctg_cnn_nested_regression_"
        ) as tmp:

            root = Path(tmp)

            for scenario, reader, target in ROTATIONS:

                inputs = make_synthetic_inputs(
                    scenario, reader, target
                )

                raw, ids, y, folds = inputs[:4]

                original_raw = raw.copy()
                original_y = y.copy(deep=True)
                original_folds = folds.copy(deep=True)

                original_scores = (
                    inputs[4].copy(deep=True)
                    if scenario == "B"
                    else None
                )

                for condition in CONDITIONS:

                    with self.subTest(
                        scenario=scenario,
                        reader=reader,
                        condition=condition,
                    ):

                        output = output_path(
                            root,
                            scenario,
                            reader,
                            target,
                            condition,
                        )

                        result = run_case(
                            inputs,
                            scenario,
                            reader,
                            target,
                            condition,
                            output,
                        )

                        pred = result["predictions"]

                        self.assertEqual(len(pred), 72)

                        self.assertEqual(
                            len(result["metrics"]), 15
                        )

                        self.assertEqual(
                            len(result["settings"]), 15
                        )

                        self.assertEqual(
                            len(result["normalization"]),
                            60,
                        )

                        self.assertEqual(
                            len(result["inner_validation"]),
                            45,
                        )

                        self.assertFalse(
                            pred.duplicated(
                                ["repeat", "sequence_id"]
                            ).any()
                        )

                        self.assertTrue(
                            pred["scenario"].eq(scenario).all()
                        )

                        self.assertTrue(
                            pred["reader"]
                            .fillna("").eq(reader).all()
                        )

                        self.assertTrue(
                            pred["target"].eq(target).all()
                        )

                        self.assertTrue(
                            pred["model"].eq("CNN").all()
                        )

                        self.assertTrue(
                            np.isfinite(
                                pred[["y_pred", "y_score"]]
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
                            pred[keys].sort_values(keys)
                            .reset_index(drop=True),
                            heldout.sort_values(keys)
                            .reset_index(drop=True),
                            check_dtype=False,
                        )

                        np.testing.assert_allclose(
                            pred["y_true"].to_numpy(),
                            y.loc[
                                pred["sequence_id"]
                            ].to_numpy(),
                            atol=1e-10,
                            rtol=1e-10,
                        )

                        manifest = json.loads(
                            (output / "run.json")
                            .read_text()
                        )

                        self.assertEqual(
                            manifest["status"],
                            "completed",
                        )

                        settings, _ = (
                            cnn.cnn_ablation_contract(
                                condition,
                                scenario,
                                reader,
                                target,
                            )
                        )

                        for key, value in settings.items():

                            self.assertEqual(
                                manifest["settings"][key],
                                value,
                            )

                        identity = (
                            cnn.cnn_checkpoint_identity(
                                manifest
                            )
                        )

                        self.assertEqual(
                            len(marker_hashes(output)),
                            15,
                        )

                        for repeat in range(1, 4):

                            for outer_fold in range(1, 6):

                                cnn.validate_cnn_checkpoint_identity(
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

                        np.testing.assert_array_equal(
                            raw, original_raw
                        )

                        pd.testing.assert_series_equal(
                            y, original_y
                        )

                        pd.testing.assert_frame_equal(
                            folds, original_folds
                        )

                        if original_scores is not None:

                            pd.testing.assert_series_equal(
                                inputs[4],
                                original_scores,
                            )

                        total_predictions += len(pred)
                        completed += 1

                        print(
                            output.name,
                            "| Predictions: 72",
                            "| Checkpoints: 15",
                            "| PASS",
                            flush=True,
                        )

        self.assertFalse(root.exists())
        self.assertEqual(completed, 12)
        self.assertEqual(total_predictions, 864)
        self.assertEqual(total_checkpoints, 180)


class CNNAblationResumeTests(unittest.TestCase):

    def test_resume_result_equivalence(self):

        completed = 0
        preserved = 0

        with tempfile.TemporaryDirectory(
            prefix="ctg_cnn_resume_regression_"
        ) as tmp:

            root = Path(tmp)

            for scenario, reader, target, condition in RESUME_CASES:

                with self.subTest(
                    scenario=scenario,
                    reader=reader,
                    condition=condition,
                ):

                    inputs = make_synthetic_inputs(
                        scenario, reader, target
                    )

                    output = output_path(
                        root,
                        scenario,
                        reader,
                        target,
                        condition,
                    )

                    baseline = run_case(
                        inputs,
                        scenario,
                        reader,
                        target,
                        condition,
                        output,
                    )

                    before = marker_hashes(output)

                    self.assertEqual(len(before), 15)

                    missing = eu.fold_directory(
                        output, 3, 5
                    )

                    self.assertTrue(
                        missing.resolve()
                        .is_relative_to(root.resolve())
                    )

                    removed = str(
                        (missing / "completed.json")
                        .relative_to(output)
                    )

                    shutil.rmtree(missing)

                    manifest_path = output / "run.json"

                    manifest = json.loads(
                        manifest_path.read_text()
                    )

                    manifest["status"] = "running"

                    eu.atomic_write_json(
                        manifest_path, manifest
                    )

                    with patch.object(
                        cnn,
                        "fit_model",
                        wraps=cnn.fit_model,
                    ) as fit:

                        resumed = run_case(
                            inputs,
                            scenario,
                            reader,
                            target,
                            condition,
                            output,
                            resume=True,
                        )

                        self.assertEqual(
                            fit.call_count, 3
                        )

                    compare_results(baseline, resumed)

                    after = marker_hashes(output)

                    self.assertEqual(len(after), 15)

                    for marker, checksum in before.items():

                        if marker == removed:
                            continue

                        self.assertEqual(
                            after[marker], checksum
                        )

                        preserved += 1

                    final = json.loads(
                        manifest_path.read_text()
                    )

                    self.assertEqual(
                        final["status"], "completed"
                    )

                    completed += 1

                    print(
                        output.name,
                        "| Tables: 6/6",
                        "| Preserved: 14",
                        "| Refitted: 1",
                        "| PASS",
                        flush=True,
                    )

        self.assertFalse(root.exists())
        self.assertEqual(completed, 4)
        self.assertEqual(preserved, 56)


class CNNAblationCompatibilityTests(unittest.TestCase):

    def test_legacy_full_nested_equivalence(self):

        completed = 0

        with tempfile.TemporaryDirectory(
            prefix="ctg_cnn_legacy_regression_"
        ) as tmp:

            root = Path(tmp)

            for scenario, reader, target in ROTATIONS:

                with self.subTest(
                    scenario=scenario,
                    reader=reader,
                ):

                    inputs = make_synthetic_inputs(
                        scenario, reader, target
                    )

                    case_root = (
                        root / f"{scenario}_{reader}"
                    )

                    legacy = run_case(
                        inputs,
                        scenario,
                        reader,
                        target,
                        None,
                        case_root / "legacy",
                    )

                    full = run_case(
                        inputs,
                        scenario,
                        reader,
                        target,
                        "full",
                        output_path(
                            case_root,
                            scenario,
                            reader,
                            target,
                            "full",
                        ),
                    )

                    compare_results(legacy, full)

                    completed += 1

                    print(
                        scenario,
                        reader or "(none)",
                        "| Legacy/full tables: 6/6",
                        "| PASS",
                        flush=True,
                    )

        self.assertFalse(root.exists())
        self.assertEqual(completed, 4)


class CNNAblationCheckpointTests(unittest.TestCase):

    def test_foreign_checkpoint_rejection(self):

        rejected = 0

        with tempfile.TemporaryDirectory(
            prefix="ctg_cnn_isolation_regression_"
        ) as tmp:

            root = Path(tmp)

            inputs = make_synthetic_inputs()

            outputs = {}

            for condition in (None, *CONDITIONS):

                output = output_path(
                    root,
                    "A", "", "D_SD",
                    condition,
                )

                run_case(
                    inputs,
                    "A", "", "D_SD",
                    condition,
                    output,
                )

                outputs[condition] = output

            for source, source_output in outputs.items():

                for dest, dest_output in outputs.items():

                    if source == dest:
                        continue

                    with self.subTest(
                        source=source,
                        destination=dest,
                    ):

                        source_fold = eu.fold_directory(
                            source_output, 1, 1
                        )

                        dest_fold = eu.fold_directory(
                            dest_output, 1, 1
                        )

                        backup = (
                            dest_fold.parent
                            / (dest_fold.name + "_backup")
                        )

                        manifest_path = (
                            dest_output / "run.json"
                        )

                        original = manifest_path.read_bytes()

                        dest_fold.rename(backup)

                        try:

                            shutil.copytree(
                                source_fold,
                                dest_fold,
                            )

                            manifest = json.loads(original)

                            manifest["status"] = "running"

                            eu.atomic_write_json(
                                manifest_path,
                                manifest,
                            )

                            with patch.object(
                                cnn,
                                "fit_model",
                                side_effect=AssertionError(
                                    "Training must not start"
                                ),
                            ) as fit:

                                with redirect_stdout(
                                    io.StringIO()
                                ):

                                    with self.assertRaisesRegex(
                                        ValueError,
                                        "checkpoint experiment identity mismatch",
                                    ):

                                        cnn.run_nested_cv(
                                            epochs=1,
                                            threads=1,
                                            device_name="cpu",
                                            synthetic_inputs=inputs,
                                            output_path=dest_output,
                                            resume=True,
                                            ablation=dest,
                                        )

                                fit.assert_not_called()

                            rejected += 1

                        finally:

                            if dest_fold.exists():
                                shutil.rmtree(dest_fold)

                            backup.rename(dest_fold)

                            manifest_path.write_bytes(
                                original
                            )

        self.assertFalse(root.exists())
        self.assertEqual(rejected, 12)

        print(
            "CNN foreign checkpoints: 12/12 rejected",
            flush=True,
        )


if __name__ == "__main__":
    unittest.main()
