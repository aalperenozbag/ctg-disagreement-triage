"""Scenario B Random Forest configuration tests."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.random_forest import (
    build_model,
    parameter_grid,
    run_nested_cv,
    main,
)


class ScenarioBRFTests(unittest.TestCase):

    def setUp(self):

        self.X = pd.DataFrame(
            np.ones((10, 91)),
            columns=[
                *[f"signal_{i}" for i in range(90)],
                "known_reader_score",
            ],
        )

        self.y = pd.Series(
            np.arange(10, dtype=float),
            name="D_B_doctor1",
        )

    def run_invalid_config(self, **kwargs):

        settings = {
            "scenario": "B",
            "reader": "doctor1",
            "target": "D_B_doctor1",
        }

        settings.update(kwargs)

        with self.assertRaises(ValueError):

            run_nested_cv(
                self.X,
                self.y,
                pd.DataFrame(),
                threads=1,
                grid=parameter_grid(),
                **settings,
            )

    def test_missing_reader_rejected(self):

        self.run_invalid_config(reader="")

    def test_invalid_reader_rejected(self):

        self.run_invalid_config(reader="doctor4")

    def test_wrong_target_rejected(self):

        self.run_invalid_config(
            target="D_B_doctor2"
        )

    def test_wrong_target_name_rejected(self):

        self.y.name = "D_SD"

        self.run_invalid_config()

    def test_missing_known_score_rejected(self):

        self.X = self.X.rename(
            columns={
                "known_reader_score": "other_feature"
            }
        )

        self.run_invalid_config()

    def test_wrong_feature_count_rejected(self):

        self.X = self.X.drop(
            columns="signal_0"
        )

        self.run_invalid_config()

    def test_scenario_a_rejects_reader(self):

        self.run_invalid_config(
            scenario="A",
            target="D_SD",
        )

    def test_invalid_scenario_rejected(self):

        self.run_invalid_config(
            scenario="C"
        )

    def test_grid_preserved(self):

        grid = parameter_grid()

        self.assertEqual(len(grid), 12)

        self.assertEqual(
            len({
                tuple(sorted(p.items()))
                for p in grid
            }),
            12,
        )

    def test_pipeline_preserved(self):

        model = build_model(
            parameter_grid()[0],
            seed=42,
            threads=1,
        )

        self.assertEqual(
            list(model.named_steps),
            [
                "imputer",
                "constant_filter",
                "regressor",
            ],
        )

        self.assertEqual(
            model.named_steps["imputer"].strategy,
            "median",
        )

        self.assertEqual(
            model.named_steps[
                "constant_filter"
            ].threshold,
            0.0,
        )

    def test_cli_b_requires_reader(self):

        with patch(
            "sys.argv",
            ["random_forest", "--scenario", "B",
             "--check-only"],
        ):

            with self.assertRaises(SystemExit) as error:

                main()

            self.assertEqual(error.exception.code, 2)

    def test_cli_a_rejects_reader(self):

        with patch(
            "sys.argv",
            ["random_forest", "--scenario", "A",
             "--reader", "doctor1", "--check-only"],
        ):

            with self.assertRaises(SystemExit) as error:

                main()

            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
