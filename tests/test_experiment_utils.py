import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.experiment_utils import (
    atomic_write_json,
    sha256_file,
    save_fold_checkpoint,
    load_fold_checkpoint,
    initialize_experiment,
    validate_resume_manifest,
)


class ExperimentUtilsTests(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.manifest = {
            "schema_version": 1,
            "stage": 7,
            "scenario": "A",
            "model": "RF",
            "target": "D_SD",
            "status": "initialized",
            "environment": {"python": "3.11"},
            "cross_validation": {
                "repeats": 3,
                "outer_folds": 5,
                "inner_folds": 3,
            },
            "settings": {"threads": 4},
            "inputs": {
                "features": {"sha256": "example"}
            },
            "git": {"commit": "test_commit"},
        }

    def test_atomic_json_and_hash(self):

        path = self.root / "test.json"

        atomic_write_json(path, {"value": 1})
        first = sha256_file(path)

        atomic_write_json(path, {"value": 2})
        second = sha256_file(path)

        self.assertNotEqual(first, second)
        self.assertEqual(len(second), 64)

    def test_missing_checkpoint(self):

        self.assertIsNone(
            load_fold_checkpoint(self.root, 1, 1)
        )

    def test_checkpoint_roundtrip(self):

        table = pd.DataFrame({
            "sequence_id": [1, 2],
            "y_pred": [10.5, 12.5],
        })

        save_fold_checkpoint(
            self.root, 1, 1,
            {"predictions.csv.gz": table},
        )

        loaded = load_fold_checkpoint(
            self.root, 1, 1
        )

        pd.testing.assert_frame_equal(
            loaded["predictions.csv.gz"],
            table,
        )

    def test_checkpoint_overwrite_rejected(self):

        tables = {
            "test.csv": pd.DataFrame({"x": [1]})
        }

        save_fold_checkpoint(
            self.root, 1, 1, tables
        )

        with self.assertRaises(FileExistsError):

            save_fold_checkpoint(
                self.root, 1, 1, tables
            )

    def test_corrupted_checkpoint_rejected(self):

        directory = save_fold_checkpoint(
            self.root, 1, 1,
            {"test.csv": pd.DataFrame({"x": [1]})},
        )

        (directory / "test.csv").write_text(
            "x\n999\n"
        )

        with self.assertRaises(ValueError):

            load_fold_checkpoint(
                self.root, 1, 1
            )

    def test_initialize_and_resume(self):

        output = self.root / "experiment"

        initialize_experiment(
            output, self.manifest
        )

        resumed = initialize_experiment(
            output,
            self.manifest,
            resume=True,
        )

        self.assertEqual(
            resumed, self.manifest
        )

    def test_existing_output_rejected(self):

        output = self.root / "experiment"

        initialize_experiment(
            output, self.manifest
        )

        with self.assertRaises(FileExistsError):

            initialize_experiment(
                output, self.manifest
            )

    def test_changed_settings_rejected(self):

        changed = {
            **self.manifest,
            "settings": {"threads": 8},
        }

        with self.assertRaises(ValueError):

            validate_resume_manifest(
                self.manifest, changed
            )

    def test_changed_inputs_rejected(self):

        changed = {
            **self.manifest,
            "inputs": {
                "features": {"sha256": "changed"}
            },
        }

        with self.assertRaises(ValueError):

            validate_resume_manifest(
                self.manifest, changed
            )

    def test_changed_commit_rejected(self):

        changed = {
            **self.manifest,
            "git": {"commit": "different"},
        }

        with self.assertRaises(ValueError):

            validate_resume_manifest(
                self.manifest, changed
            )

    def test_completed_experiment_rejected(self):

        output = self.root / "experiment"

        initialize_experiment(
            output, self.manifest
        )

        completed = {
            **self.manifest,
            "status": "completed",
        }

        atomic_write_json(
            output / "run.json",
            completed,
        )

        with self.assertRaises(ValueError):

            initialize_experiment(
                output,
                self.manifest,
                resume=True,
            )


if __name__ == "__main__":
    unittest.main()
