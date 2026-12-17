"""Regression tests for the permanent H3 delivery."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

from src import h3_figures
from src import run_h3_analysis
from src import run_h3_bootstrap


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/h3_analysis"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(name):
    return pd.read_csv(
        REPORT / name,
        keep_default_na=False,
        low_memory=False,
    )


class H3DeliveryTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.summary = read_table("bootstrap_summary.csv")
        cls.contrasts = read_table("high_low_contrasts.csv")
        cls.sensitivity = read_table(
            "train_only_sensitivity.csv"
        )
        cls.checksums = read_table("artifact_checksums.csv")
        cls.manifest = json.loads(
            (REPORT / "run.json").read_text()
        )

    def test_artifact_integrity(self):
        self.assertEqual(len(self.checksums), 25)

        expected = set(self.checksums.file) | {
            "artifact_checksums.csv"
        }

        actual = {
            path.name
            for path in REPORT.iterdir()
            if path.is_file()
            and path.name != ".DS_Store"
        }

        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 26)
        self.assertIn("findings.md", expected)

        self.assertEqual(
            self.manifest["status"],
            "final_validated",
        )

        for name, digest in (
            self.manifest["implementation_hashes"].items()
        ):
            self.assertEqual(
                sha256(ROOT / name),
                digest,
            )

        self.assertFalse(
            self.checksums.file.duplicated().any()
        )

        for row in self.checksums.itertuples(index=False):
            with self.subTest(file=row.file):
                path = REPORT / row.file
                self.assertTrue(path.is_file())
                self.assertEqual(path.stat().st_size, row.bytes)
                self.assertEqual(sha256(path), row.sha256)

    def test_runner_import_safety(self):
        self.assertTrue(callable(run_h3_analysis.main))
        self.assertTrue(callable(run_h3_bootstrap.main))
        self.assertTrue(callable(h3_figures.main))

    def test_bootstrap_settings(self):
        self.assertEqual(run_h3_bootstrap.N_BOOTSTRAP, 2000)
        self.assertEqual(run_h3_bootstrap.SEED, 42)
        self.assertEqual(run_h3_bootstrap.CONFIDENCE, 0.95)

    def test_bootstrap_summary_coverage(self):
        self.assertEqual(len(self.summary), 264)

        keys = run_h3_bootstrap.SUMMARY_KEYS

        self.assertFalse(
            self.summary.duplicated(keys).any()
        )

        self.assertTrue(
            self.summary.n_valid.eq(2000).all()
        )

    def test_bootstrap_intervals(self):
        values = self.summary[
            ["point_estimate", "ci_lower", "ci_upper"]
        ].to_numpy(dtype=float)

        self.assertTrue(np.isfinite(values).all())

        self.assertTrue(
            self.summary.ci_lower.le(
                self.summary.ci_upper
            ).all()
        )

    def test_bootstrap_draw_coverage(self):
        draws = read_table("bootstrap_draws.csv.gz")

        self.assertEqual(len(draws), 528000)

        self.assertFalse(
            draws.duplicated(
                run_h3_bootstrap.DRAW_KEYS
            ).any()
        )

        self.assertTrue(
            np.isfinite(draws.bootstrap_estimate).all()
        )

        counts = draws.groupby(
            run_h3_bootstrap.SUMMARY_KEYS,
            dropna=False,
        ).size()

        self.assertEqual(len(counts), 264)
        self.assertTrue(counts.eq(2000).all())

    def test_descriptive_error_coverage(self):
        frame = read_table(
            "descriptive_segment_errors.csv.gz"
        )

        self.assertEqual(len(frame), 74020)

        counts = frame.groupby(
            ["scenario", "reader", "model"]
        ).size()

        self.assertEqual(len(counts), 20)
        self.assertTrue(counts.eq(3701).all())
        self.assertTrue(frame.prediction_count.eq(3).all())

    def test_train_only_error_coverage(self):
        frame = read_table(
            "train_only_segment_errors.csv.gz"
        )

        self.assertEqual(len(frame), 74960)

        groups = frame.groupby(
            ["scenario", "reader", "model"]
        )

        self.assertEqual(len(groups), 20)

        self.assertTrue(
            groups.size().eq(3748).all()
        )

        self.assertTrue(
            groups.prediction_count.sum().eq(11103).all()
        )

    def test_high_low_contrasts(self):
        self.assertEqual(len(self.contrasts), 44)

        self.assertTrue(
            self.contrasts.statistic.eq(
                "High_minus_Low"
            ).all()
        )

        truth = self.contrasts.loc[
            self.contrasts.outcome_type.eq(
                "true_disagreement"
            )
        ]

        self.assertEqual(len(truth), 4)
        self.assertTrue(truth.ci_lower.gt(0).all())

        for scope in [
            "full_dataset_descriptive",
            "outer_train_only",
        ]:
            errors = self.contrasts.loc[
                self.contrasts.outcome_type.eq(
                    "prediction_error"
                )
                & self.contrasts.threshold_scope.eq(scope)
            ]

            self.assertEqual(len(errors), 20)
            self.assertEqual(
                int(errors.ci_upper.lt(0).sum()), 17
            )
            self.assertEqual(
                int(errors.ci_lower.gt(0).sum()), 0
            )
            self.assertEqual(
                int((
                    errors.ci_lower.le(0)
                    & errors.ci_upper.ge(0)
                ).sum()), 3
            )

    def test_sensitivity_direction(self):
        frame = self.sensitivity

        self.assertEqual(len(frame), 20)

        np.testing.assert_array_equal(
            np.sign(frame.descriptive_high_minus_low),
            np.sign(frame.train_only_high_minus_low),
        )

        def classify(lower, upper):
            return np.where(
                lower > 0, 1,
                np.where(upper < 0, -1, 0)
            )

        np.testing.assert_array_equal(
            classify(
                frame.descriptive_ci_lower,
                frame.descriptive_ci_upper,
            ),
            classify(
                frame.train_only_ci_lower,
                frame.train_only_ci_upper,
            ),
        )

    def test_publication_tables(self):
        frames = h3_figures.load_inputs(REPORT)

        names = [
            "h3_disagreement_intervals.csv",
            "h3_model_error_intervals.csv",
            "h3_high_low_contrasts.csv",
            "h3_sensitivity_comparison.csv",
        ]

        for name, actual in zip(names, frames):
            with self.subTest(table=name):
                pd.testing.assert_frame_equal(
                    actual.reset_index(drop=True),
                    read_table(name).reset_index(drop=True),
                    check_dtype=False,
                    check_exact=False,
                    atol=1e-10,
                    rtol=0,
                )

    def test_figure_c_no_ci_clipping(self):
        frame = self.summary.loc[
            self.summary.scenario.eq("B")
            & self.summary.outcome_type.eq(
                "prediction_error"
            )
            & self.summary.threshold_scope.eq(
                "full_dataset_descriptive"
            )
            & self.summary.statistic.isin(
                h3_figures.STATISTICS
            )
        ]

        self.assertEqual(len(frame), 45)
        self.assertTrue(frame.ci_lower.ge(0).all())
        self.assertLess(frame.ci_upper.max(), 4.0)

        self.assertEqual(
            self.manifest["figure_delivery"][
                "figure_c_shared_y_limit"
            ],
            [0, 4],
        )

    def test_figure_files(self):
        pngs = sorted(REPORT.glob("h3_figure_*.png"))
        pdfs = sorted(REPORT.glob("h3_figure_*.pdf"))

        self.assertEqual(len(pngs), 5)
        self.assertEqual(len(pdfs), 5)

        self.assertEqual(
            {path.stem for path in pngs},
            {path.stem for path in pdfs},
        )

        for path in pngs:
            with self.subTest(file=path.name):
                with Image.open(path) as image:
                    image.verify()

                with Image.open(path) as image:
                    self.assertGreater(min(image.size), 1000)
                    self.assertAlmostEqual(
                        image.info["dpi"][0],
                        300,
                        delta=1,
                    )

        for path in pdfs:
            self.assertTrue(
                path.read_bytes().startswith(b"%PDF-")
            )

    def test_figure_generator_provenance(self):
        delivery = self.manifest["figure_delivery"]

        self.assertEqual(
            delivery["generator_sha256"],
            sha256(ROOT / "src/h3_figures.py"),
        )

        self.assertTrue(
            delivery["figure_a_panel_specific_y_scales"]
        )

        self.assertTrue(
            delivery["figure_e_point_estimates_only"]
        )

        self.assertFalse(delivery["model_retraining"])

    def test_existing_output_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            sentinel = output / "preserve.txt"
            sentinel.write_text("preserve")

            with self.assertRaises(AssertionError):
                h3_figures.build_figures(REPORT, output)

            self.assertEqual(
                sentinel.read_text(), "preserve"
            )


if __name__ == "__main__":
    unittest.main()
