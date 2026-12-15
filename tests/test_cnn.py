import io
import sys
import tempfile
import unittest

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src"),
)

import cnn


class CNNEarlyStoppingTests(unittest.TestCase):

    def test_early_stopping_restores_best_state(self):

        model = nn.Linear(1, 1, bias=False)
        state = {"epoch": 0}

        errors = [5.0, 3.0, 1.0] + [2.0] * 30

        def fake_train(
            model, loader, optimizer, criterion, device
        ):
            state["epoch"] += 1

            with torch.no_grad():
                model.weight.fill_(float(state["epoch"]))

            return 0.5

        def fake_predict(model, loader, device):

            error = errors[state["epoch"] - 1]

            return (
                np.array([error], dtype=np.float32),
                np.array([0.0], dtype=np.float32),
            )

        self.assertEqual(cnn.PATIENCE, 15)

        with patch.object(
            cnn, "train_epoch", side_effect=fake_train
        ), patch.object(
            cnn, "predict", side_effect=fake_predict
        ), redirect_stdout(io.StringIO()):

            history, best_epoch, best_mae = cnn.fit_model(
                model=model,
                train_loader=None,
                validation_loader=None,
                device=torch.device("cpu"),
                max_epochs=40,
            )

        self.assertEqual(len(history), 18)
        self.assertEqual(state["epoch"], 18)
        self.assertEqual(best_epoch, 3)
        self.assertEqual(best_mae, 1.0)
        self.assertEqual(model.weight.item(), 3.0)

        self.assertEqual(
            [row["epoch"] for row in history],
            list(range(1, 19)),
        )

        self.assertEqual(
            history[-1]["validation_mae"], 2.0
        )


class CNNOutputTests(unittest.TestCase):

    def test_output_files_and_missing_metrics(self):

        results = {
            "predictions": pd.DataFrame({
                "sequence_id": [1, 2, 3],
                "y_true": [10.0, 12.0, 14.0],
                "y_pred": [10.5, 11.5, 13.0],
            }),
            "metrics": pd.DataFrame({
                "mae": [0.5, 1.0, 1.5],
                "rmse": [0.7, 1.2, 1.7],
                "spearman": [0.9, 0.8, 0.7],
                "pr_auc_ap": [0.8, 0.7, np.nan],
            }),
            "settings": pd.DataFrame({
                "selected_epochs": [3, 5, 7],
                "patience": [15, 15, 15],
            }),
            "history": pd.DataFrame({
                "epoch": [1, 2, 3],
                "validation_mae": [3.0, 2.0, 1.0],
            }),
            "normalization": pd.DataFrame({
                "fhr_mean": [139.0],
                "fhr_std": [14.0],
                "ua_mean": [24.0],
                "ua_std": [16.0],
            }),
            "inner_validation": pd.DataFrame({
                "inner_fold": [1, 2, 3],
                "best_epoch": [3, 5, 7],
            }),
        }

        expected_files = {
            "predictions.csv.gz": "predictions",
            "fold_metrics.csv": "metrics",
            "model_settings.csv": "settings",
            "training_history.csv": "history",
            "normalization_settings.csv": "normalization",
            "inner_validation.csv": "inner_validation",
        }

        with tempfile.TemporaryDirectory() as tmp:

            output = Path(tmp) / "cnn"

            with redirect_stdout(io.StringIO()):
                summary = cnn.save_cnn_results(
                    results, output
                )

            self.assertEqual(
                {p.name for p in output.iterdir()},
                set(expected_files) | {"model_summary.csv"},
            )

            for filename, key in expected_files.items():

                path = output / filename

                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)

                pd.testing.assert_frame_equal(
                    pd.read_csv(path),
                    results[key],
                    check_dtype=False,
                )

            saved_summary = pd.read_csv(
                output / "model_summary.csv",
                index_col=0,
            )

            expected_summary = results["metrics"].agg(
                ["mean", "std", "count"]
            )

            pd.testing.assert_frame_equal(
                saved_summary,
                expected_summary,
                check_dtype=False,
            )

            self.assertAlmostEqual(
                summary.loc["mean", "mae"], 1.0
            )

            self.assertEqual(
                summary.loc["count", "pr_auc_ap"], 2
            )

        self.assertFalse(output.exists())


class CNNCLITests(unittest.TestCase):

    def test_pilot_default_epochs(self):

        with patch.object(cnn, "run_pilot") as pilot:

            with patch("sys.argv", ["cnn.py", "--pilot"]):
                cnn.main()

            pilot.assert_called_once_with(5, 4, "cpu")

    def test_full_requires_explicit_epochs(self):

        with patch.object(cnn, "run_nested_cv") as full:

            with patch("sys.argv", ["cnn.py", "--full"]):

                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        cnn.main()

                self.assertEqual(exc.exception.code, 2)

            full.assert_not_called()

    def test_explicit_full_configuration(self):

        with patch.object(cnn, "run_nested_cv") as full:

            with patch("sys.argv", [
                "cnn.py",
                "--full",
                "--epochs", "100",
                "--threads", "4",
                "--device", "mps",
            ]):
                cnn.main()

            full.assert_called_once_with(100, 4, "mps")

    def test_invalid_epochs_rejected(self):

        with patch.object(cnn, "run_pilot") as pilot:

            with patch("sys.argv", [
                "cnn.py", "--pilot", "--epochs", "0"
            ]):

                with redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        cnn.main()

                self.assertEqual(exc.exception.code, 2)

            pilot.assert_not_called()


if __name__ == "__main__":
    unittest.main()
