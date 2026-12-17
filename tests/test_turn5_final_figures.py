"""Tests for final Turn 5 visualization."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.turn5_final_figures import (
    prepare_plot_data,
    build_final,
    sha256,
)

ROOT = Path(__file__).resolve().parent.parent

MINE = (
    ROOT / "results/2026-12-17/mine-budget-analysis"
)

ALPEREN = (
    ROOT / "results/2026-12-17/alperen-turn5"
)


class TestFinalFigures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.summary = pd.read_csv(
            MINE / "budget_summary.csv"
        )

        cls.points = pd.read_csv(
            ALPEREN / "point_estimates.csv"
        )

    def test_complete_coverage(self):

        data = prepare_plot_data(
            self.summary, self.points
        )

        self.assertEqual(len(data), 210)

        self.assertEqual(
            len(data[data.rotation == "A"]), 42
        )

        self.assertEqual(
            len(data[
                data.rotation == "B-reader-mean"
            ]), 42
        )

    def test_random_estimand_alignment(self):

        data = prepare_plot_data(
            self.summary, self.points
        )

        random = data[data.strategy == "S0"]

        np.testing.assert_array_equal(
            random.plot_estimate,
            random.ci_reference_estimate,
        )

        self.assertEqual(len(random), 30)

    def test_nonrandom_estimates_preserved(self):

        data = prepare_plot_data(
            self.summary, self.points
        )

        other = data[data.strategy != "S0"]

        np.testing.assert_array_equal(
            other.plot_estimate,
            other.estimate,
        )

    def test_missing_recall_row_rejected(self):

        index = self.summary[
            self.summary.metric == "recall_at_k"
        ].index[0]

        bad = self.summary.drop(index)

        with self.assertRaises(ValueError):

            prepare_plot_data(bad, self.points)

    def test_duplicate_recall_key_rejected(self):

        bad = self.summary.copy()

        indices = bad[
            bad.metric == "recall_at_k"
        ].index[:2]

        bad.loc[indices[1]] = bad.loc[indices[0]]

        with self.assertRaises(ValueError):

            prepare_plot_data(bad, self.points)

    def test_invalid_ci_rejected(self):

        bad = self.summary.copy()

        index = bad[
            bad.metric == "recall_at_k"
        ].index[0]

        bad.loc[index, "ci_low"] = 0.9
        bad.loc[index, "ci_high"] = 0.1

        with self.assertRaises(ValueError):

            prepare_plot_data(bad, self.points)

    def test_nonfinite_ci_rejected(self):

        bad = self.summary.copy()

        index = bad[
            bad.metric == "recall_at_k"
        ].index[0]

        bad.loc[index, "ci_low"] = np.nan

        with self.assertRaises(ValueError):

            prepare_plot_data(bad, self.points)

    def test_incomplete_bootstrap_rejected(self):

        bad = self.summary.copy()

        index = bad[
            bad.metric == "recall_at_k"
        ].index[0]

        bad.loc[index, "n_valid"] = 1999

        with self.assertRaises(ValueError):

            prepare_plot_data(bad, self.points)

    def test_point_mismatch_rejected(self):

        bad = self.points.copy()

        bad.loc[
            bad.index[0], "recall_at_k"
        ] += 0.01

        with self.assertRaises(AssertionError):

            prepare_plot_data(self.summary, bad)

    def test_invalid_random_estimand_rejected(self):

        bad = self.summary.copy()

        mask = (
            bad.metric.eq("recall_at_k")
            & bad.strategy.eq("S0")
        )

        bad.loc[mask, "ci_estimand"] = (
            "strategy_metric"
        )

        with self.assertRaises(ValueError):

            prepare_plot_data(bad, self.points)

    def test_invalid_strategy_estimand_rejected(self):

        bad = self.summary.copy()

        mask = (
            bad.metric.eq("recall_at_k")
            & bad.strategy.eq("S4")
        )

        bad.loc[mask, "ci_estimand"] = (
            "expected_random_review"
        )

        with self.assertRaises(ValueError):

            prepare_plot_data(bad, self.points)

    def test_existing_output_protected(self):

        with tempfile.TemporaryDirectory() as tmp:

            with self.assertRaises(FileExistsError):

                build_final(
                    MINE, ALPEREN, Path(tmp)
                )

    def test_complete_final_generation(self):

        with tempfile.TemporaryDirectory() as tmp:

            output = Path(tmp) / "final"

            build_final(MINE, ALPEREN, output)

            expected = {
                "figure3_scenario_a.png",
                "figure3_scenario_a.pdf",
                "scenario_b_budget_recall.png",
                "scenario_b_budget_recall.pdf",
                "plot_data.csv",
                "reader_level_results.csv",
                "relative_improvement_10pct.csv",
                "primary_holm_comparisons.csv",
                "run.json",
                "artifact_checksums.csv",
            }

            self.assertEqual(
                {p.name for p in output.iterdir()},
                expected,
            )

            run = json.loads(
                (output / "run.json").read_text()
            )

            self.assertTrue(
                run["confidence_intervals_included"]
            )

            self.assertTrue(
                run["holm_comparisons_included"]
            )

            self.assertFalse(run["model_retraining"])

            self.assertEqual(
                run["bootstrap_repetitions"], 2000
            )

            for filename, count in [
                ("plot_data.csv", 84),
                ("reader_level_results.csv", 126),
                ("relative_improvement_10pct.csv", 10),
                ("primary_holm_comparisons.csv", 48),
            ]:

                self.assertEqual(
                    len(pd.read_csv(output / filename)),
                    count,
                )

            manifest = pd.read_csv(
                output / "artifact_checksums.csv"
            )

            self.assertEqual(len(manifest), 9)

            for row in manifest.itertuples(index=False):

                path = output / row.file

                self.assertEqual(
                    path.stat().st_size, row.bytes
                )

                self.assertEqual(
                    sha256(path), row.sha256
                )


if __name__ == "__main__":
    unittest.main()
