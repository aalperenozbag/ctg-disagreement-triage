"""Permanent regression tests for review-selection error analysis."""

import contextlib
import io
import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pandas.testing import assert_frame_equal

from src import error_analysis as ea
from src.experiment_utils import sha256_file


def make_predictions(n=240):

    ids = np.arange(1, n + 1)

    return pd.DataFrame({
        "sequence_id": ids,
        "source_record_group": (ids - 1) // 2 + 1,
        "scenario": "A",
        "reader": "",
        "model": "RF",
        "target": "D_SD",
        "repeat": 1,
        "outer_fold": 1,
        "D_high": ids % 2,
        "y_true": np.where(ids % 2, 20.0, 5.0),
        "y_pred": np.linspace(1, 20, n),
        "y_score": np.linspace(1, 20, n),
    })


def make_records(n=240, budget=20):

    base = make_predictions(n)

    return pd.concat([
        ea.classify_fold_errors(
            base.assign(repeat=repeat),
            budget,
        )
        for repeat in (1, 2, 3)
    ], ignore_index=True)


def make_raw(n):

    raw = np.zeros(
        (n, 3, 1024),
        dtype=np.float32,
    )

    raw[:, 0, :] = 140
    raw[:, 1, :] = 25
    raw[:, 2, :] = 60

    raw[:, 0, :50] = np.nan
    raw[:, 1, :20] = np.nan
    raw[:, 2, :800] = np.nan

    return raw


def make_quality(n):

    return pd.DataFrame({
        "sequence_id": np.arange(1, n + 1),
        "fhr_missing_ratio": 50 / 1024,
        "ua_missing_ratio": 20 / 1024,
        "afm_missing_ratio": 800 / 1024,
    })


def make_output_fixture():

    records = make_records(20)

    aggregated = ea.aggregate_selection_errors(
        records
    )

    examples = ea.select_error_examples(
        aggregated,
        n_per_type=1,
    )

    details = ea.build_example_details(
        examples,
        records,
    )

    examples = ea.attach_signal_quality(
        examples,
        make_quality(20),
    )

    signals = ea.load_example_signals(
        examples,
        raw=make_raw(20),
        sequence_ids=np.arange(1, 21),
    )

    return records, examples, details, signals


class TestFoldClassification(unittest.TestCase):

    def setUp(self):

        self.base = make_predictions(20)

    def test_all_official_budgets(self):

        for budget, expected in (
            (5, 1),
            (10, 2),
            (15, 3),
            (20, 4),
            (30, 6),
            (50, 10),
        ):

            with self.subTest(budget=budget):

                result = ea.classify_fold_errors(
                    self.base,
                    budget,
                )

                self.assertEqual(
                    int(result.selected.sum()),
                    expected,
                )

                self.assertTrue(
                    result.budget_k.eq(expected).all()
                )

    def test_confusion_counts(self):

        result = ea.classify_fold_errors(
            self.base,
            20,
        )

        counts = result.error_type.value_counts()

        self.assertEqual(counts["true_positive"], 2)
        self.assertEqual(counts["missed_high"], 8)
        self.assertEqual(counts["false_alarm"], 2)
        self.assertEqual(counts["true_negative"], 8)

    def test_fold_summary(self):

        result = ea.classify_fold_errors(
            self.base,
            20,
        )

        summary = ea.summarize_fold_errors(
            result
        ).iloc[0]

        self.assertEqual(summary.n, 20)
        self.assertEqual(summary.k, 4)
        self.assertAlmostEqual(summary.recall_at_k, 0.2)
        self.assertAlmostEqual(summary.precision_at_k, 0.5)

    def test_deterministic_ties(self):

        base = self.base.assign(y_score=1.0)

        for seed in (42, 43, 44):

            shuffled = base.sample(
                frac=1,
                random_state=seed,
            )

            result = ea.classify_fold_errors(
                shuffled,
                20,
            )

            selected = sorted(
                result.loc[
                    result.selected,
                    "sequence_id",
                ]
            )

            self.assertEqual(
                selected,
                [1, 2, 3, 4],
            )

    def test_selection_label_independence(self):

        first = ea.classify_fold_errors(
            self.base,
            20,
        )

        second = ea.classify_fold_errors(
            self.base.assign(
                D_high=1 - self.base.D_high
            ),
            20,
        )

        np.testing.assert_array_equal(
            first.selected,
            second.selected,
        )

        np.testing.assert_array_equal(
            first.score_rank,
            second.score_rank,
        )

    def test_signed_and_absolute_errors(self):

        result = ea.classify_fold_errors(
            self.base,
            20,
        )

        expected = (
            self.base.y_pred - self.base.y_true
        )

        np.testing.assert_allclose(
            result.signed_error,
            expected,
        )

        np.testing.assert_allclose(
            result.absolute_error,
            expected.abs(),
        )

    def test_input_not_modified(self):

        original = self.base.copy(deep=True)

        ea.classify_fold_errors(
            self.base,
            20,
        )

        assert_frame_equal(
            self.base,
            original,
        )

    def test_invalid_fold_inputs(self):

        invalid = [
            self.base.iloc[:0],
            self.base.drop(columns="y_score"),
            pd.concat([
                self.base,
                self.base.iloc[:1],
            ]),
            self.base.assign(D_high=2),
            self.base.assign(y_score=np.inf),
            self.base.assign(source_record_group=np.nan),
            self.base.assign(
                repeat=np.arange(len(self.base))
            ),
        ]

        for index, frame in enumerate(invalid):

            with self.subTest(case=index):

                with self.assertRaises(ValueError):

                    ea.classify_fold_errors(
                        frame,
                        20,
                    )

        with self.assertRaises(ValueError):

            ea.classify_fold_errors(
                self.base,
                17,
            )


class TestRepeatAggregation(unittest.TestCase):

    def setUp(self):

        self.records = make_records()

    def test_repeat_coverage(self):

        aggregated = ea.aggregate_selection_errors(
            self.records
        )

        self.assertEqual(len(self.records), 720)
        self.assertEqual(len(aggregated), 240)

        self.assertTrue(
            aggregated.sequence_id.is_unique
        )

        self.assertTrue(
            aggregated.repeat_count.eq(3).all()
        )

    def test_known_percentiles(self):

        aggregated = ea.aggregate_selection_errors(
            self.records
        ).set_index("sequence_id")

        self.assertAlmostEqual(
            aggregated.loc[
                1, "mean_score_percentile"
            ],
            0.0,
        )

        self.assertAlmostEqual(
            aggregated.loc[
                240, "mean_score_percentile"
            ],
            1.0,
        )

    def test_confusion_count_consistency(self):

        result = ea.aggregate_selection_errors(
            self.records
        )

        expected = (
            result.high_count
            - result.missed_high_count
            + result.false_alarm_count
        )

        np.testing.assert_array_equal(
            result.selected_count,
            expected,
        )

    def test_duplicate_repeat_rejected(self):

        duplicated = pd.concat([
            self.records,
            self.records.iloc[:1],
        ])

        with self.assertRaises(ValueError):

            ea.aggregate_selection_errors(
                duplicated
            )

    def test_incomplete_repeat_rejected(self):

        with self.assertRaises(ValueError):

            ea.aggregate_selection_errors(
                self.records.iloc[1:]
            )

    def test_invalid_rank_rejected(self):

        invalid = self.records.copy()

        invalid.loc[0, "score_rank"] = 0

        with self.assertRaises(ValueError):

            ea.aggregate_selection_errors(
                invalid
            )

    def test_input_not_modified(self):

        original = self.records.copy(deep=True)

        ea.aggregate_selection_errors(
            self.records
        )

        assert_frame_equal(
            self.records,
            original,
        )


class TestExampleSelection(unittest.TestCase):

    def setUp(self):

        self.records = make_records()

        self.aggregated = (
            ea.aggregate_selection_errors(
                self.records
            )
        )

    def test_twenty_examples_per_type(self):

        result = ea.select_error_examples(
            self.aggregated
        )

        self.assertEqual(len(result), 40)

        for error_type in (
            "missed_high",
            "false_alarm",
        ):

            part = result[
                result.example_type.eq(error_type)
            ]

            self.assertEqual(len(part), 20)

            self.assertEqual(
                part.source_record_group.nunique(),
                20,
            )

            self.assertEqual(
                part.example_rank.tolist(),
                list(range(1, 21)),
            )

            self.assertTrue(
                part[f"{error_type}_count"]
                .gt(0).all()
            )

    def test_known_example_priority(self):

        result = ea.select_error_examples(
            self.aggregated,
            n_per_type=1,
        )

        selected = dict(zip(
            result.example_type,
            result.sequence_id,
        ))

        self.assertEqual(
            selected["missed_high"],
            1,
        )

        self.assertEqual(
            selected["false_alarm"],
            240,
        )

    def test_input_order_independence(self):

        first = ea.select_error_examples(
            self.aggregated
        )

        second = ea.select_error_examples(
            self.aggregated.sample(
                frac=1,
                random_state=42,
            )
        )

        assert_frame_equal(first, second)

    def test_group_restriction(self):

        aggregated = self.aggregated.assign(
            source_record_group=1
        )

        restricted = ea.select_error_examples(
            aggregated
        )

        unrestricted = ea.select_error_examples(
            aggregated,
            unique_groups=False,
        )

        self.assertEqual(len(restricted), 2)
        self.assertEqual(len(unrestricted), 40)

    def test_insufficient_candidates(self):

        result = ea.select_error_examples(
            self.aggregated,
            n_per_type=1000,
        )

        self.assertLess(len(result), 2000)

        self.assertTrue(
            result.requested_count.eq(1000).all()
        )

    def test_empty_error_candidates(self):

        base = make_predictions(20)

        base["D_high"] = (
            base.sequence_id.gt(16).astype(int)
        )

        records = pd.concat([
            ea.classify_fold_errors(
                base.assign(repeat=repeat),
                20,
            )
            for repeat in (1, 2, 3)
        ], ignore_index=True)

        aggregated = ea.aggregate_selection_errors(
            records
        )

        examples = ea.select_error_examples(
            aggregated
        )

        self.assertTrue(examples.empty)

        summary = ea.build_selection_summary(
            examples
        )

        self.assertEqual(
            summary.selected_count.tolist(),
            [0, 0],
        )

    def test_repeat_details(self):

        examples = ea.select_error_examples(
            self.aggregated
        )

        details = ea.build_example_details(
            examples,
            self.records,
        )

        self.assertEqual(len(details), 120)

        for _, part in details.groupby([
            "example_type",
            "sequence_id",
        ]):

            self.assertEqual(
                set(part.repeat),
                {1, 2, 3},
            )

    def test_invalid_selection_arguments(self):

        for value in (0, -1, True, 1.5):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    ea.select_error_examples(
                        self.aggregated,
                        n_per_type=value,
                    )

        with self.assertRaises(ValueError):

            ea.select_error_examples(
                self.aggregated,
                unique_groups="yes",
            )

    def test_invalid_confusion_counts(self):

        invalid = self.aggregated.copy()

        invalid.loc[0, "missed_high_count"] = 4

        with self.assertRaises(ValueError):

            ea.select_error_examples(invalid)

    def test_selection_input_not_modified(self):

        original = self.aggregated.copy(deep=True)

        ea.select_error_examples(
            self.aggregated
        )

        assert_frame_equal(
            self.aggregated,
            original,
        )


class TestSignalMatching(unittest.TestCase):

    def setUp(self):

        self.raw = make_raw(20)

        self.ids = np.arange(1, 21)

        self.examples = pd.DataFrame({
            "sequence_id": [20, 1, 10],
        })

    def test_signal_id_alignment(self):

        self.raw[:, 0, 100] = self.ids

        signals = ea.load_example_signals(
            self.examples,
            raw=self.raw[::-1],
            sequence_ids=self.ids[::-1],
        )

        for seq in (20, 1, 10):

            self.assertEqual(
                signals[seq]["fhr"][100],
                seq,
            )

    def test_afm_availability(self):

        signals = ea.load_example_signals(
            self.examples,
            raw=self.raw,
            sequence_ids=self.ids,
        )

        for signal in signals.values():

            afm = signal["afm_availability"]

            self.assertEqual(
                set(np.unique(afm)),
                {0, 1},
            )

            self.assertEqual(
                int(afm.sum()),
                224,
            )

    def test_missingness_alignment(self):

        signals = ea.load_example_signals(
            self.examples,
            raw=self.raw,
            sequence_ids=self.ids,
        )

        expected = np.array([
            50 / 1024,
            20 / 1024,
            800 / 1024,
        ])

        for signal in signals.values():

            np.testing.assert_allclose(
                signal["missing_ratios"],
                expected,
                atol=1e-10,
                rtol=0,
            )

    def test_quality_join(self):

        result = ea.attach_signal_quality(
            self.examples,
            make_quality(20),
        )

        self.assertEqual(
            result.sequence_id.tolist(),
            [20, 1, 10],
        )

        self.assertTrue(
            result.fhr_missing_ratio
            .eq(50 / 1024).all()
        )

    def test_invalid_quality_inputs(self):

        quality = make_quality(20)

        invalid = [
            quality.drop(
                columns="fhr_missing_ratio"
            ),
            quality.assign(
                fhr_missing_ratio=1.5
            ),
            quality.assign(
                ua_missing_ratio=np.nan
            ),
            quality.iloc[:10],
            pd.concat([
                quality,
                quality.iloc[:1],
            ]),
        ]

        for index, frame in enumerate(invalid):

            with self.subTest(case=index):

                with self.assertRaises(ValueError):

                    ea.attach_signal_quality(
                        self.examples,
                        frame,
                    )

    def test_invalid_raw_inputs(self):

        invalid = [
            (self.raw, None),
            (self.raw[:, :, :100], self.ids),
            (
                np.zeros(
                    self.raw.shape,
                    dtype=np.int32,
                ),
                self.ids,
            ),
            (self.raw, self.ids[:-1]),
            (self.raw, np.ones(20)),
            (
                np.full(self.raw.shape, np.inf),
                self.ids,
            ),
        ]

        for index, (raw, ids) in enumerate(invalid):

            with self.subTest(case=index):

                with self.assertRaises(ValueError):

                    ea.load_example_signals(
                        self.examples,
                        raw=raw,
                        sequence_ids=ids,
                    )

    def test_raw_input_not_modified(self):

        original = self.raw.copy()

        signals = ea.load_example_signals(
            self.examples,
            raw=self.raw,
            sequence_ids=self.ids,
        )

        signals[1]["fhr"][100] = -999

        np.testing.assert_array_equal(
            self.raw,
            original,
        )


class TestVisualization(unittest.TestCase):

    def test_missing_intervals(self):

        cases = [
            (
                [np.nan, np.nan, 1, np.nan, 2],
                [(0, 2), (3, 4)],
            ),
            ([1, 2, 3], []),
            ([1, 2, np.nan], [(2, 3)]),
            (
                np.full(1024, np.nan),
                [(0, 1024)],
            ),
        ]

        for values, expected in cases:

            self.assertEqual(
                ea.missing_signal_runs(
                    np.asarray(values)
                ),
                expected,
            )

    def test_invalid_plot_signal(self):

        _, examples, _, signals = (
            make_output_fixture()
        )

        signal = signals[
            examples.iloc[0].sequence_id
        ]

        invalid = [
            {
                **signal,
                "afm_availability":
                    np.full(1024, 60),
            },
            {
                **signal,
                "missing_ratios": np.zeros(3),
            },
            {
                **signal,
                "fhr": np.zeros(10),
            },
        ]

        for frame in invalid:

            with self.assertRaises(ValueError):

                ea.validate_plot_signal(frame)

    def test_all_missing_channels(self):

        signal = {
            "fhr": np.full(1024, np.nan),
            "ua": np.full(1024, np.nan),
            "afm_availability": np.zeros(1024),
            "missing_ratios": np.ones(3),
        }

        fig, axes = plt.subplots(3, 1)

        try:

            ea.draw_example_signal_axes(
                axes,
                signal,
            )

            for ax in axes[:2]:

                self.assertTrue(
                    any(
                        text.get_text()
                        == "No valid samples"
                        for text in ax.texts
                    )
                )

        finally:

            plt.close(fig)

    def test_png_pdf_generation(self):

        _, examples, details, signals = (
            make_output_fixture()
        )

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)

            for _, example in examples.iterrows():

                part = details[
                    details.example_type.eq(
                        example.example_type
                    )
                    & details.sequence_id.eq(
                        example.sequence_id
                    )
                ]

                for suffix in ("png", "pdf"):

                    path = ea.plot_error_example(
                        example,
                        part,
                        signals[example.sequence_id],
                        root / (
                            f"{example.example_type}"
                            f".{suffix}"
                        ),
                    )

                    self.assertGreater(
                        path.stat().st_size,
                        1000,
                    )

                    with path.open("rb") as file:

                        header = file.read(8)

                    if suffix == "png":

                        self.assertEqual(
                            header,
                            b"\x89PNG\r\n\x1a\n",
                        )

                    else:

                        self.assertTrue(
                            header.startswith(b"%PDF")
                        )

            for suffix in ("png", "pdf"):

                path = ea.plot_error_overview(
                    examples,
                    root / f"figure5.{suffix}",
                )

                self.assertGreater(
                    path.stat().st_size,
                    1000,
                )

            self.assertEqual(
                len(list(root.iterdir())),
                6,
            )

        self.assertEqual(
            len(plt.get_fignums()),
            0,
        )


class TestOutputManagement(unittest.TestCase):

    def test_manifest_and_artifact_integrity(self):

        records, examples, details, signals = (
            make_output_fixture()
        )

        with tempfile.TemporaryDirectory() as tmp:

            output = Path(tmp) / "analysis"

            result = ea.write_error_outputs(
                output,
                records,
                examples,
                details,
                signals,
                {"synthetic_test": True},
            )

            self.assertEqual(
                result.resolve(),
                output.resolve(),
            )

            manifest = json.loads(
                (output / "manifest.json")
                .read_text()
            )

            expected = {
                "status": "completed",
                "prediction_count": 60,
                "unique_segments": 20,
                "selected_examples": 2,
                "repeat_detail_count": 6,
                "artifact_count": 12,
                "figure5_created": True,
                "model_retraining": False,
            }

            for key, value in expected.items():

                self.assertEqual(
                    manifest[key],
                    value,
                )

            checksums = pd.read_csv(
                output / "artifact_checksums.csv"
            )

            self.assertEqual(len(checksums), 12)

            for row in checksums.itertuples():

                path = output / row.path

                self.assertEqual(
                    path.stat().st_size,
                    row.bytes,
                )

                self.assertEqual(
                    sha256_file(path),
                    row.sha256,
                )

            self.assertEqual(
                sha256_file(
                    output / "artifact_checksums.csv"
                ),
                manifest[
                    "artifact_checksums_sha256"
                ],
            )

    def test_existing_output_protection(self):

        records, examples, details, signals = (
            make_output_fixture()
        )

        with tempfile.TemporaryDirectory() as tmp:

            output = Path(tmp) / "existing"

            output.mkdir()

            sentinel = output / "original.txt"

            sentinel.write_text("unchanged")

            before = sha256_file(sentinel)

            with self.assertRaises(ValueError):

                ea.write_error_outputs(
                    output,
                    records,
                    examples,
                    details,
                    signals,
                    {},
                )

            self.assertEqual(
                sha256_file(sentinel),
                before,
            )

            self.assertEqual(
                list(output.iterdir()),
                [sentinel],
            )

    def test_failed_run_cleanup(self):

        records, examples, details, signals = (
            make_output_fixture()
        )

        with tempfile.TemporaryDirectory() as tmp:

            root = Path(tmp)

            output = root / "failed"

            with patch(
                "src.error_analysis.plot_error_example",
                side_effect=RuntimeError(
                    "Synthetic plotting failure"
                ),
            ):

                with self.assertRaises(RuntimeError):

                    ea.write_error_outputs(
                        output,
                        records,
                        examples,
                        details,
                        signals,
                        {},
                    )

            self.assertFalse(output.exists())

            self.assertEqual(
                list(root.iterdir()),
                [],
            )

    def test_empty_example_output(self):

        records, examples, details, _ = (
            make_output_fixture()
        )

        with tempfile.TemporaryDirectory() as tmp:

            output = Path(tmp) / "empty"

            ea.write_error_outputs(
                output,
                records,
                examples.iloc[:0],
                details.iloc[:0],
                {},
                {"synthetic_test": True},
            )

            manifest = json.loads(
                (output / "manifest.json")
                .read_text()
            )

            self.assertEqual(
                manifest["selected_examples"],
                0,
            )

            self.assertEqual(
                manifest["artifact_count"],
                6,
            )

            self.assertFalse(
                manifest["figure5_created"]
            )

            self.assertFalse(
                (output / "figures").exists()
            )


class TestCLI(unittest.TestCase):

    def test_all_experiment_identities(self):

        identities = {
            ea.error_experiment_id(
                model,
                scenario,
                reader,
                budget,
            )
            for model in (
                "RF",
                "CNN",
                "XGBoost",
                "Ridge",
                "Ridge_Raters",
            )
            for scenario, reader in (
                ("A", ""),
                ("B", "doctor1"),
                ("B", "doctor2"),
                ("B", "doctor3"),
            )
            for budget in ea.BUDGETS
        }

        self.assertEqual(
            len(identities),
            120,
        )

    def test_invalid_experiment_identities(self):

        invalid = [
            ("Logistic", "A", "", 20),
            ("RF", "C", "", 20),
            ("RF", "A", "doctor1", 20),
            ("RF", "B", "", 20),
            ("RF", "B", "doctor4", 20),
            ("RF", "A", "", 17),
        ]

        for arguments in invalid:

            with self.subTest(arguments=arguments):

                with self.assertRaises(ValueError):

                    ea.error_experiment_id(
                        *arguments
                    )

    def test_invalid_cli_arguments(self):

        common = [
            "--predictions", "unused.csv",
            "--model", "RF",
            "--budget", "20",
        ]

        invalid = [
            [
                "--scenario", "A",
                "--reader", "doctor1",
                "--check-only",
            ],
            [
                "--scenario", "B",
                "--check-only",
            ],
            [
                "--scenario", "A",
                "--check-only",
                "--run",
            ],
            [
                "--scenario", "A",
                "--check-only",
                "--n-per-type", "0",
            ],
            [
                "--scenario", "A",
                "--check-only",
                "--output", "unused",
            ],
        ]

        for arguments in invalid:

            with self.subTest(arguments=arguments):

                with contextlib.redirect_stderr(
                    io.StringIO()
                ):

                    with self.assertRaises(
                        SystemExit
                    ) as raised:

                        ea.main(
                            common + arguments
                        )

                self.assertEqual(
                    raised.exception.code,
                    2,
                )


if __name__ == "__main__":

    unittest.main()
