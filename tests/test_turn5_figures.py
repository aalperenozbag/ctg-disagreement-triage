"""Unit tests for Turn 5 budget-recall visualization."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.turn5_figures import (
    BUDGETS,
    STRATEGIES,
    ROTATIONS,
    KEYS,
    validate_points,
    validate_intervals,
    relative_improvement,
    plot_budget_curve,
    build_preview,
    sha256,
)


def make_points():

    rows = []

    for rotation in ROTATIONS:
        for budget in BUDGETS:
            for strategy in STRATEGIES:

                recall = budget / 100

                if strategy == "S4":
                    recall = min(1, recall * 4)

                elif strategy == "S5":
                    recall = min(1, recall * 3)

                elif strategy == "oracle":
                    recall = min(1, recall * 5)

                rows.append({
                    "rotation": rotation,
                    "budget_pct": budget,
                    "strategy": strategy,
                    "recall_at_k": recall,
                    "precision_at_k": 0.5,
                    "mean_selected_disagreement": 5.0,
                })

    return pd.DataFrame(rows)


def make_intervals(points):

    ci = points[KEYS].copy()

    ci["recall_ci_low"] = np.maximum(
        0,
        points.recall_at_k - 0.02
    )

    ci["recall_ci_high"] = np.minimum(
        1,
        points.recall_at_k + 0.02
    )

    return ci


class TestPointValidation(unittest.TestCase):

    def setUp(self):
        self.points = make_points()

    def test_complete_points(self):
        result = validate_points(self.points)
        self.assertEqual(len(result), 210)

    def test_missing_row(self):
        with self.assertRaises(ValueError):
            validate_points(self.points.iloc[:-1])

    def test_duplicate_row(self):
        bad = pd.concat([
            self.points,
            self.points.iloc[[0]]
        ])

        with self.assertRaises(ValueError):
            validate_points(bad)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            validate_points(
                self.points.drop(columns="recall_at_k")
            )

    def test_invalid_recall(self):
        self.points.loc[0, "recall_at_k"] = 1.1

        with self.assertRaises(ValueError):
            validate_points(self.points)

    def test_invalid_precision(self):
        self.points.loc[0, "precision_at_k"] = -0.1

        with self.assertRaises(ValueError):
            validate_points(self.points)

    def test_nan_recall(self):
        self.points.loc[0, "recall_at_k"] = np.nan

        with self.assertRaises(ValueError):
            validate_points(self.points)

    def test_infinite_recall(self):
        self.points.loc[0, "recall_at_k"] = np.inf

        with self.assertRaises(ValueError):
            validate_points(self.points)

    def test_negative_disagreement(self):
        self.points.loc[
            0, "mean_selected_disagreement"
        ] = -1

        with self.assertRaises(ValueError):
            validate_points(self.points)

    def test_unknown_strategy(self):
        self.points.loc[0, "strategy"] = "unknown"

        with self.assertRaises(ValueError):
            validate_points(self.points)

    def test_unknown_budget(self):
        self.points.loc[0, "budget_pct"] = 99

        with self.assertRaises(ValueError):
            validate_points(self.points)


class TestConfidenceIntervals(unittest.TestCase):

    def setUp(self):
        self.points = validate_points(make_points())
        self.ci = make_intervals(self.points)

    def test_valid_intervals(self):
        result = validate_intervals(
            self.points, self.ci
        )

        self.assertEqual(len(result), 210)

    def test_missing_interval(self):
        with self.assertRaises(ValueError):
            validate_intervals(
                self.points, self.ci.iloc[:-1]
            )

    def test_duplicate_interval(self):
        bad = pd.concat([
            self.ci,
            self.ci.iloc[[0]]
        ])

        with self.assertRaises(ValueError):
            validate_intervals(self.points, bad)

    def test_reversed_bounds(self):
        self.ci.loc[0, "recall_ci_low"] = 0.9
        self.ci.loc[0, "recall_ci_high"] = 0.1

        with self.assertRaises(ValueError):
            validate_intervals(self.points, self.ci)

    def test_negative_lower_bound(self):
        self.ci.loc[0, "recall_ci_low"] = -0.01

        with self.assertRaises(ValueError):
            validate_intervals(self.points, self.ci)

    def test_upper_bound_above_one(self):
        self.ci.loc[0, "recall_ci_high"] = 1.01

        with self.assertRaises(ValueError):
            validate_intervals(self.points, self.ci)

    def test_nonfinite_interval(self):
        self.ci.loc[0, "recall_ci_low"] = np.nan

        with self.assertRaises(ValueError):
            validate_intervals(self.points, self.ci)

    def test_mismatched_rotation(self):
        self.ci.loc[0, "rotation"] = "unknown"

        with self.assertRaises(ValueError):
            validate_intervals(self.points, self.ci)


class TestRelativeImprovement(unittest.TestCase):

    def test_expected_improvement(self):

        result = relative_improvement(make_points())

        self.assertEqual(len(result), 10)

        s4 = result[result.strategy == "S4"]
        s5 = result[result.strategy == "S5"]

        np.testing.assert_allclose(
            s4.relative_improvement_pct, 300
        )

        np.testing.assert_allclose(
            s5.relative_improvement_pct, 200
        )

        np.testing.assert_allclose(
            s4.recall_gain_pp, 30
        )

    def test_zero_random_baseline(self):

        points = make_points()

        mask = (
            (points.rotation == "A")
            & (points.budget_pct == 10)
            & (points.strategy == "S0")
        )

        points.loc[mask, "recall_at_k"] = 0

        result = relative_improvement(points)

        a = result[result.rotation == "A"]

        self.assertTrue(a.recall_ratio.isna().all())

        self.assertTrue(
            a.relative_improvement_pct.isna().all()
        )


class TestFigureGeneration(unittest.TestCase):

    def test_preview_artifacts(self):

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)
            source = root / "points.csv"
            output = root / "preview"

            make_points().to_csv(source, index=False)

            build_preview(source, output)

            expected = {
                "figure3_scenario_a.png",
                "figure3_scenario_a.pdf",
                "scenario_b_budget_recall.png",
                "scenario_b_budget_recall.pdf",
                "plot_data.csv",
                "reader_level_results.csv",
                "relative_improvement_10pct.csv",
                "run.json",
                "artifact_checksums.csv",
            }

            self.assertEqual(
                {p.name for p in output.iterdir()},
                expected
            )

            self.assertEqual(
                len(pd.read_csv(output / "plot_data.csv")),
                84
            )

            self.assertEqual(
                len(pd.read_csv(
                    output / "reader_level_results.csv"
                )),
                126
            )

            manifest = json.loads(
                (output / "run.json").read_text()
            )

            self.assertFalse(
                manifest["confidence_intervals_included"]
            )

            self.assertFalse(manifest["model_retraining"])

            checksums = pd.read_csv(
                output / "artifact_checksums.csv"
            )

            self.assertEqual(len(checksums), 8)

            for row in checksums.itertuples(index=False):
                self.assertEqual(
                    sha256(output / row.file),
                    row.sha256
                )

    def test_confidence_interval_figures(self):

        points = validate_points(make_points())

        merged = validate_intervals(
            points, make_intervals(points)
        )

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)

            for rotation in ["A", "B-mean"]:

                destination = root / rotation

                plot_budget_curve(
                    merged,
                    rotation,
                    destination,
                    with_ci=True
                )

                for extension in [".png", ".pdf"]:
                    path = destination.with_suffix(
                        extension
                    )

                    self.assertTrue(path.is_file())

                    self.assertGreater(
                        path.stat().st_size, 0
                    )

    def test_existing_output_protection(self):

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)
            source = root / "points.csv"
            output = root / "existing"

            make_points().to_csv(source, index=False)

            output.mkdir()

            marker = output / "protected.txt"
            marker.write_text("unchanged")

            with self.assertRaises(FileExistsError):
                build_preview(source, output)

            self.assertEqual(
                marker.read_text(), "unchanged"
            )


if __name__ == "__main__":
    unittest.main()
