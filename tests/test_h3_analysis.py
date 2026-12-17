"""Persistent tests for H3 analysis infrastructure."""

import unittest
import warnings

import numpy as np
import pandas as pd

from scipy.stats import kruskal, spearmanr

from src import h3_analysis as h3


def descriptive_sample():
    """Synthetic segments with unequal source-group sizes."""
    return pd.DataFrame({
        "sequence_id": np.arange(1, 13),
        "source_record_group": [
            "A", "A", "A", "B", "B", "C",
            "C", "C", "C", "D", "D", "D",
        ],
        "missingness_group": [
            "Low", "Medium", "High",
            "Low", "High",
            "Low", "Medium", "Medium", "High",
            "Low", "Medium", "High",
        ],
        "D_SD": [
            1., 4., 8., 2., 9., 3.,
            5., 6., 10., 4., 7., 11.,
        ],
        "fhr_missing_ratio": [
            .01, .04, .10, .02, .12, .025,
            .05, .06, .15, .03, .07, .20,
        ],
        "threshold_scope": "full_dataset_descriptive",
    })


class H3InputTests(unittest.TestCase):

    def test_require(self):
        h3.require(True, "valid")

        with self.assertRaisesRegex(ValueError, "invalid"):
            h3.require(False, "invalid")

    def test_official_targets(self):
        self.assertEqual(h3.target_for_reader(), "D_SD")

        for reader in ("doctor1", "doctor2", "doctor3"):
            with self.subTest(reader=reader):
                self.assertEqual(
                    h3.target_for_reader(reader),
                    f"D_B_{reader}",
                )

    def test_invalid_reader(self):
        for reader in ("doctor4", "unknown", None):
            with self.subTest(reader=reader):
                with self.assertRaises(ValueError):
                    h3.target_for_reader(reader)

    def test_invalid_prediction_tables(self):
        frame = pd.DataFrame({
            "model": ["RF", "RF"],
            "target": ["D_SD", "D_SD"],
        })

        invalid = [
            frame.iloc[:0],
            frame.assign(model=["RF", "CNN"]),
            frame.assign(model="Logistic"),
            frame.assign(target="D_B_doctor1"),
        ]

        for sample in invalid:
            with self.assertRaises(ValueError):
                h3.validate_h3_predictions(
                    sample, None, None
                )


class H3StratificationTests(unittest.TestCase):

    def test_known_tertiles(self):
        lower, upper = h3.fit_missingness_thresholds(
            [0., .25, .50, .75]
        )

        self.assertAlmostEqual(lower, .25)
        self.assertAlmostEqual(upper, .50)

    def test_boundary_and_tie_assignment(self):
        actual = h3.assign_missingness_groups(
            [0., .2, .2, .3, .5, .5, .8, 1.],
            .2,
            .5,
        )

        np.testing.assert_array_equal(
            actual,
            [
                "Low", "Low", "Low",
                "Medium", "Medium", "Medium",
                "High", "High",
            ],
        )

    def test_constant_missingness(self):
        values = np.full(10, .2)

        lower, upper = h3.fit_missingness_thresholds(
            values
        )

        self.assertAlmostEqual(lower, upper)

        self.assertTrue(
            np.all(
                h3.assign_missingness_groups(
                    values, lower, upper
                ) == "Low"
            )
        )

    def test_invalid_threshold_inputs(self):
        for values in (
            [], [np.nan], [np.inf],
            [-.1], [1.1], [[.1, .2]],
        ):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    h3.fit_missingness_thresholds(values)

    def test_invalid_assignment_inputs(self):
        for values, lower, upper in (
            ([.1], .8, .2),
            ([.1], -.1, .5),
            ([.1], .2, 1.1),
            ([np.nan], .2, .5),
            ([1.1], .2, .5),
        ):
            with self.assertRaises(ValueError):
                h3.assign_missingness_groups(
                    values, lower, upper
                )

    def test_descriptive_scope(self):
        frame = descriptive_sample().drop(
            columns=["missingness_group", "threshold_scope"]
        )

        original = frame.copy(deep=True)

        result, thresholds = h3.build_descriptive_strata(
            frame
        )

        self.assertEqual(len(result), 12)
        self.assertEqual(len(thresholds), 1)

        self.assertTrue(
            result.threshold_scope.eq(
                "full_dataset_descriptive"
            ).all()
        )

        self.assertEqual(
            thresholds.fit_segment_count.iloc[0], 12
        )

        pd.testing.assert_frame_equal(frame, original)

    def test_train_only_threshold_invariance(self):
        segment = pd.DataFrame({
            "sequence_id": [1, 2, 3, 4, 5],
            "source_record_group": ["A", "B", "C", "D", "E"],
            "fhr_missing_ratio": [0., .3, .6, .1, .9],
        })

        folds = segment[
            ["sequence_id", "source_record_group"]
        ].assign(
            repeat=1,
            outer_fold=1,
            seed=42,
            outer_role=[
                "train", "train", "train", "test", "test"
            ],
        )

        actual, thresholds = h3.build_train_only_strata(
            segment, folds
        )

        changed = segment.copy()
        changed.loc[
            changed.sequence_id.isin([4, 5]),
            "fhr_missing_ratio",
        ] = [.8, .2]

        _, changed_thresholds = h3.build_train_only_strata(
            changed, folds
        )

        pd.testing.assert_frame_equal(
            thresholds, changed_thresholds
        )

        self.assertAlmostEqual(
            thresholds.lower_threshold.iloc[0], .2
        )

        self.assertAlmostEqual(
            thresholds.upper_threshold.iloc[0], .4
        )

        self.assertEqual(set(actual.sequence_id), {4, 5})

        self.assertTrue(
            actual.threshold_scope.eq(
                "outer_train_only"
            ).all()
        )

    def test_train_test_group_overlap_rejected(self):
        segment = pd.DataFrame({
            "sequence_id": [1, 2, 3],
            "source_record_group": ["A", "B", "A"],
            "fhr_missing_ratio": [.1, .2, .3],
        })

        folds = segment[
            ["sequence_id", "source_record_group"]
        ].assign(
            repeat=1,
            outer_fold=1,
            seed=42,
            outer_role=["train", "train", "test"],
        )

        with self.assertRaisesRegex(
            ValueError, "source-group overlap"
        ):
            h3.build_train_only_strata(segment, folds)


class H3StatisticsTests(unittest.TestCase):

    def setUp(self):
        self.frame = descriptive_sample()

    def test_group_summary(self):
        result = h3.summarize_descriptive_groups(
            self.frame, "D_SD"
        ).set_index("missingness_group")

        np.testing.assert_allclose(
            result.loc[
                ["Low", "Medium", "High"], "mean"
            ],
            [2.5, 5.5, 9.5],
        )

        np.testing.assert_array_equal(
            result.n_segments, [4, 4, 4]
        )

        for name in h3.GROUP_NAMES:
            values = self.frame.loc[
                self.frame.missingness_group.eq(name),
                "D_SD",
            ]

            self.assertAlmostEqual(
                result.loc[name, "std"],
                values.std(ddof=1),
            )

            self.assertAlmostEqual(
                result.loc[name, "median"],
                values.median(),
            )

    def test_kruskal_wallis_reference(self):
        actual = h3.kruskal_wallis_summary(
            self.frame, "D_SD"
        )

        expected = kruskal(
            [1, 2, 3, 4],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
        )

        self.assertAlmostEqual(
            actual["h_statistic"], expected.statistic
        )

        self.assertAlmostEqual(
            actual["p_value"], expected.pvalue
        )

        self.assertAlmostEqual(
            actual["epsilon_squared"],
            np.clip((expected.statistic - 2) / 9, 0, 1),
        )

        self.assertFalse(actual["cluster_adjusted"])

    def test_spearman_reference(self):
        actual = h3.spearman_summary(
            self.frame, "D_SD"
        )

        expected = spearmanr(
            self.frame.fhr_missing_ratio,
            self.frame.D_SD,
        )

        self.assertAlmostEqual(
            actual["spearman_rho"], expected.statistic
        )

        self.assertAlmostEqual(
            actual["p_value"], expected.pvalue
        )

        self.assertFalse(actual["cluster_adjusted"])

    def test_constant_outcomes(self):
        frame = self.frame.assign(D_SD=1.)

        kw = h3.kruskal_wallis_summary(frame, "D_SD")
        sp = h3.spearman_summary(frame, "D_SD")

        self.assertEqual(kw["status"], "constant_outcome")
        self.assertEqual(sp["status"], "constant_input")

        self.assertTrue(np.isnan(kw["p_value"]))
        self.assertTrue(np.isnan(sp["p_value"]))

    def test_empty_stratum(self):
        frame = self.frame[
            self.frame.missingness_group.ne("High")
        ]

        result = h3.kruskal_wallis_summary(
            frame, "D_SD"
        )

        self.assertEqual(
            result["status"], "insufficient_group_size"
        )

        self.assertTrue(np.isnan(result["p_value"]))

    def test_invalid_descriptive_samples(self):
        invalid = [
            self.frame.iloc[:0],
            pd.concat([
                self.frame, self.frame.iloc[[0]]
            ]),
            self.frame.assign(D_SD=np.nan),
            self.frame.assign(source_record_group=None),
            self.frame.assign(missingness_group="Unknown"),
            self.frame.assign(
                threshold_scope="outer_train_only"
            ),
        ]

        for frame in invalid:
            with self.assertRaises(ValueError):
                h3.validate_descriptive_sample(
                    frame, "D_SD"
                )

    def test_outcome_metadata(self):
        groups, tests = h3.analyze_descriptive_outcome(
            self.frame, "D_SD"
        )

        self.assertEqual(len(groups), 3)
        self.assertEqual(len(tests), 2)

        self.assertTrue(
            tests.hypothesis_family.eq(
                "A_true_disagreement"
            ).all()
        )

        self.assertEqual(
            set(tests.test),
            {"kruskal_wallis", "spearman"},
        )

    def test_wrong_outcome_rejected(self):
        with self.assertRaises(ValueError):
            h3.analyze_descriptive_outcome(
                self.frame, "D_SD", reader="doctor1"
            )


class H3MultipleTestingTests(unittest.TestCase):

    def test_known_bh_adjustment(self):
        actual = h3.benjamini_hochberg(
            [.01, .04, .03, .002]
        )

        np.testing.assert_allclose(
            actual, [.02, .04, .04, .008]
        )

    def test_empty_family(self):
        self.assertEqual(
            h3.benjamini_hochberg([]).size, 0
        )

    def test_invalid_p_values(self):
        for values in (
            [-.1], [1.1], [np.nan], [np.inf], [[.1]]
        ):
            with self.assertRaises(ValueError):
                h3.benjamini_hochberg(values)

    def test_undefined_hypothesis_preserves_family_size(self):
        frame = descriptive_sample()

        tables = []

        for reader in ("doctor1", "doctor2", "doctor3"):
            target = f"D_B_{reader}"

            sample = frame.assign(
                **{target: frame.D_SD}
            )

            _, tests = h3.analyze_descriptive_outcome(
                sample, target, reader=reader
            )

            tables.append(tests)

        tests = pd.concat(tables, ignore_index=True)

        mask = (
            tests.reader.eq("doctor3")
            & tests.test.eq("kruskal_wallis")
        )

        tests.loc[mask, "status"] = "constant_outcome"
        tests.loc[mask, "p_value"] = np.nan

        result = h3.adjust_hypothesis_families(tests)

        kw = result[
            result.test.eq("kruskal_wallis")
        ]

        self.assertTrue(kw.family_size.eq(3).all())
        self.assertTrue(kw.family_valid_tests.eq(2).all())

        self.assertTrue(
            kw.loc[
                kw.reader.eq("doctor3"),
                "p_adjusted_bh",
            ].isna().all()
        )

        valid = kw[kw.status.eq("ok")]

        expected = h3.benjamini_hochberg(
            [*valid.p_value, 1.]
        )[:2]

        np.testing.assert_allclose(
            valid.p_adjusted_bh, expected
        )

    def test_duplicate_hypotheses_rejected(self):
        _, tests = h3.analyze_descriptive_outcome(
            descriptive_sample(), "D_SD"
        )

        with self.assertRaises(ValueError):
            h3.adjust_hypothesis_families(
                pd.concat([tests, tests])
            )



def synthetic_heldout_errors():
    """Repeated synthetic predictions with known errors."""

    rows = []

    for sequence_id in range(1, 13):

        group = (sequence_id - 1) // 3

        stratum = (
            "Low", "Medium", "High"
        )[(sequence_id - 1) % 3]

        for repeat in (1, 2, 3):

            truth = float(sequence_id)

            error = float(
                sequence_id + repeat
            ) * (-1 if repeat == 2 else 1)

            rows.append({
                "sequence_id": sequence_id,
                "source_record_group": group,
                "scenario": "A",
                "reader": "",
                "model": "RF",
                "target": "D_SD",
                "repeat": repeat,
                "fhr_missing_ratio": {
                    "Low": .01,
                    "Medium": .04,
                    "High": .10,
                }[stratum],
                "descriptive_group": stratum,
                "train_only_group": stratum,
                "y_true": truth,
                "y_pred": truth + error,
                "signed_error": error,
                "absolute_error": abs(error),
                "squared_error": error ** 2,
            })

    return pd.DataFrame(rows)


class H3ErrorAggregationTests(unittest.TestCase):

    def setUp(self):
        self.errors = synthetic_heldout_errors()

    def test_descriptive_row_counts(self):

        result = h3.aggregate_segment_errors(
            self.errors,
            scope="descriptive",
        )

        self.assertEqual(len(result), 12)

        self.assertTrue(result.sequence_id.is_unique)
        self.assertTrue(result.repeat_count.eq(3).all())
        self.assertTrue(result.prediction_count.eq(3).all())

        self.assertEqual(
            result.prediction_count.sum(), 36
        )

        self.assertTrue(
            result.threshold_scope.eq(
                "full_dataset_descriptive"
            ).all()
        )

    def test_known_segment_error_metrics(self):

        result = h3.aggregate_segment_errors(
            self.errors
        ).set_index("sequence_id")

        row = result.loc[1]

        # Signed errors for segment 1: 2, -3, 4.

        self.assertAlmostEqual(
            row.mean_signed_error, 1.
        )

        self.assertAlmostEqual(
            row.segment_mae, 3.
        )

        self.assertAlmostEqual(
            row.segment_mse, 29 / 3
        )

        self.assertAlmostEqual(
            row.segment_rmse, np.sqrt(29 / 3)
        )

        self.assertAlmostEqual(
            row.mean_prediction, 2.
        )

    def test_independent_error_metrics(self):

        result = h3.aggregate_segment_errors(
            self.errors
        ).set_index("sequence_id")

        for sequence_id, part in self.errors.groupby(
            "sequence_id"
        ):

            errors = (
                part.y_pred.to_numpy()
                - part.y_true.to_numpy()
            )

            row = result.loc[sequence_id]

            with self.subTest(sequence_id=sequence_id):

                self.assertAlmostEqual(
                    row.segment_mae,
                    np.mean(np.abs(errors)),
                )

                self.assertAlmostEqual(
                    row.segment_mse,
                    np.mean(errors ** 2),
                )

                self.assertAlmostEqual(
                    row.segment_rmse,
                    np.sqrt(np.mean(errors ** 2)),
                )

                self.assertAlmostEqual(
                    row.mean_signed_error,
                    np.mean(errors),
                )

    def test_fixed_stratum_equivalence(self):

        descriptive = h3.aggregate_segment_errors(
            self.errors,
            scope="descriptive",
        )

        train_only = h3.aggregate_segment_errors(
            self.errors,
            scope="train_only",
        )

        pd.testing.assert_frame_equal(
            descriptive.drop(columns="threshold_scope"),
            train_only.drop(columns="threshold_scope"),
        )

        self.assertTrue(
            train_only.threshold_scope.eq(
                "outer_train_only"
            ).all()
        )

    def test_changing_stratum_membership(self):

        changed = self.errors.copy()

        mask = (
            changed.sequence_id.eq(1)
            & changed.repeat.eq(2)
        )

        changed.loc[mask, "train_only_group"] = "High"

        result = h3.aggregate_segment_errors(
            changed,
            scope="train_only",
        )

        self.assertEqual(len(result), 13)

        self.assertEqual(
            result.sequence_id.nunique(), 12
        )

        self.assertEqual(
            result.prediction_count.sum(), 36
        )

        first = result[
            result.sequence_id.eq(1)
        ].set_index("missingness_group")

        self.assertEqual(
            first.loc["Low", "prediction_count"], 2
        )

        self.assertEqual(
            first.loc["High", "prediction_count"], 1
        )

        self.assertAlmostEqual(
            first.loc["Low", "segment_mae"], 3.
        )

        self.assertAlmostEqual(
            first.loc["High", "segment_mae"], 3.
        )

    def test_prediction_weighted_error_preservation(self):

        changed = self.errors.copy()

        mask = (
            changed.sequence_id.mod(4).eq(0)
            & changed.repeat.eq(2)
        )

        changed.loc[mask, "train_only_group"] = (
            changed.loc[mask, "train_only_group"].map({
                "Low": "Medium",
                "Medium": "High",
                "High": "Low",
            })
        )

        result = h3.aggregate_segment_errors(
            changed,
            scope="train_only",
        )

        self.assertEqual(
            result.prediction_count.sum(), len(changed)
        )

        for name in h3.GROUP_NAMES:

            raw = changed[
                changed.train_only_group.eq(name)
            ]

            aggregated = result[
                result.missingness_group.eq(name)
            ]

            with self.subTest(stratum=name):

                self.assertEqual(
                    aggregated.prediction_count.sum(),
                    len(raw),
                )

                self.assertAlmostEqual(
                    np.average(
                        aggregated.segment_mae,
                        weights=aggregated.prediction_count,
                    ),
                    raw.absolute_error.mean(),
                )

                self.assertAlmostEqual(
                    np.average(
                        aggregated.segment_mse,
                        weights=aggregated.prediction_count,
                    ),
                    raw.squared_error.mean(),
                )

    def test_duplicate_predictions_rejected(self):

        duplicate = pd.concat([
            self.errors,
            self.errors.iloc[[0]],
        ], ignore_index=True)

        for scope in ("descriptive", "train_only"):

            with self.subTest(scope=scope):

                with self.assertRaisesRegex(
                    ValueError,
                    "Duplicate repeated predictions",
                ):
                    h3.aggregate_segment_errors(
                        duplicate, scope=scope
                    )

    def test_incomplete_descriptive_repeats_rejected(self):

        incomplete = self.errors.iloc[1:].copy()

        with self.assertRaisesRegex(
            ValueError,
            "Incomplete descriptive repeat coverage",
        ):
            h3.aggregate_segment_errors(
                incomplete,
                scope="descriptive",
            )

    def test_invalid_scope_rejected(self):

        with self.assertRaises(ValueError):

            h3.aggregate_segment_errors(
                self.errors,
                scope="unknown",
            )

    def test_input_order_invariance(self):

        shuffled = self.errors.sample(
            frac=1,
            random_state=42,
        )

        for scope in ("descriptive", "train_only"):

            expected = h3.aggregate_segment_errors(
                self.errors, scope=scope
            )

            actual = h3.aggregate_segment_errors(
                shuffled, scope=scope
            )

            pd.testing.assert_frame_equal(
                actual,
                expected,
                check_exact=False,
                atol=1e-12,
                rtol=1e-12,
            )

    def test_input_not_modified(self):

        original = self.errors.copy(deep=True)

        h3.aggregate_segment_errors(
            self.errors,
            scope="descriptive",
        )

        h3.aggregate_segment_errors(
            self.errors,
            scope="train_only",
        )

        pd.testing.assert_frame_equal(
            self.errors, original
        )

    def test_prediction_error_metadata(self):

        aggregated = h3.aggregate_segment_errors(
            self.errors,
            scope="descriptive",
        )

        groups, tests = h3.analyze_descriptive_outcome(
            aggregated,
            "segment_mae",
            model="RF",
            outcome_type="prediction_error",
        )

        self.assertEqual(len(groups), 3)
        self.assertEqual(len(tests), 2)

        for table in (groups, tests):

            self.assertTrue(table.model.eq("RF").all())
            self.assertTrue(table.scenario.eq("A").all())
            self.assertTrue(table.target.eq("D_SD").all())

            self.assertTrue(
                table.hypothesis_family.eq(
                    "A_prediction_error"
                ).all()
            )

    def test_invalid_error_metadata_rejected(self):

        aggregated = h3.aggregate_segment_errors(
            self.errors
        )

        for column, value in (
            ("scenario", "B"),
            ("reader", "doctor1"),
            ("target", "D_B_doctor1"),
            ("model", "CNN"),
            ("threshold_scope", "outer_train_only"),
        ):

            invalid = aggregated.assign(
                **{column: value}
            )

            with self.subTest(column=column):

                with self.assertRaises(ValueError):

                    h3.analyze_descriptive_outcome(
                        invalid,
                        "segment_mae",
                        model="RF",
                        outcome_type="prediction_error",
                    )



class H3BootstrapFoundationTests(unittest.TestCase):

    def test_source_group_draw_shape(self):

        groups, draws = h3.make_source_group_draws(
            ["A", "A", "B", "C", "C", "D"],
            n_bootstrap=200,
            seed=42,
        )

        np.testing.assert_array_equal(
            groups, ["A", "B", "C", "D"]
        )

        self.assertEqual(draws.shape, (200, 4))
        self.assertTrue(np.issubdtype(draws.dtype, np.integer))
        self.assertTrue((draws >= 0).all())
        self.assertTrue((draws.sum(axis=1) == 4).all())

    def test_independent_source_group_draws(self):

        groups, draws = h3.make_source_group_draws(
            ["A", "B", "C", "D"],
            n_bootstrap=200,
            seed=42,
        )

        rng = np.random.default_rng(42)

        expected = np.stack([
            np.bincount(
                rng.integers(0, 4, size=4),
                minlength=4,
            )
            for _ in range(200)
        ])

        np.testing.assert_array_equal(draws, expected)

    def test_seed_reproducibility(self):

        values = ["A", "A", "B", "C", "D"]

        _, first = h3.make_source_group_draws(
            values, n_bootstrap=200, seed=42
        )

        _, second = h3.make_source_group_draws(
            values, n_bootstrap=200, seed=42
        )

        _, different = h3.make_source_group_draws(
            values, n_bootstrap=200, seed=43
        )

        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, different))

    def test_group_order_invariance(self):

        values = ["C", "A", "B", "A", "D"]

        groups1, draws1 = h3.make_source_group_draws(
            values, n_bootstrap=200, seed=42
        )

        groups2, draws2 = h3.make_source_group_draws(
            values[::-1], n_bootstrap=200, seed=42
        )

        np.testing.assert_array_equal(groups1, groups2)
        np.testing.assert_array_equal(draws1, draws2)

    def test_group_row_weights(self):

        weights = h3.source_group_row_weights(
            ["A", "A", "B", "C", "D", "D"],
            ["A", "B", "C", "D"],
            np.array([2, 0, 1, 1]),
        )

        np.testing.assert_array_equal(
            weights, [2, 2, 0, 1, 1, 1]
        )

    def test_invalid_source_groups(self):

        for values in (
            [], ["A"], ["A", "A"], ["A", None]
        ):

            with self.subTest(values=values):

                with self.assertRaises(ValueError):

                    h3.make_source_group_draws(values)

    def test_invalid_draw_parameters(self):

        for kwargs in (
            {"n_bootstrap": 0},
            {"n_bootstrap": -1},
            {"n_bootstrap": 2.5},
            {"seed": -1},
        ):

            with self.subTest(kwargs=kwargs):

                with self.assertRaises(ValueError):

                    h3.make_source_group_draws(
                        ["A", "B"], **kwargs
                    )

    def test_invalid_row_weights(self):

        for weights in (
            np.array([-1, 3]),
            np.array([1, 0]),
            np.array([1.5, .5]),
            np.array([1, 1, 0]),
        ):

            with self.subTest(weights=weights):

                with self.assertRaises(ValueError):

                    h3.source_group_row_weights(
                        ["A", "B"],
                        ["A", "B"],
                        weights,
                    )

    def test_percentile_interval_reference(self):

        values = np.arange(1., 201.)

        actual = h3.bootstrap_percentile_interval(
            values
        )

        expected = np.quantile(
            values, [.025, .975]
        )

        self.assertEqual(actual["status"], "ok")
        self.assertEqual(actual["n_valid"], 200)

        np.testing.assert_allclose(
            [actual["ci_lower"], actual["ci_upper"]],
            expected,
        )

        self.assertAlmostEqual(
            actual["bootstrap_mean"], values.mean()
        )

        self.assertAlmostEqual(
            actual["bootstrap_std"], values.std(ddof=1)
        )

    def test_valid_fraction_boundary(self):

        accepted = np.r_[
            np.arange(190.), np.full(10, np.nan)
        ]

        rejected = np.r_[
            np.arange(189.), np.full(11, np.nan)
        ]

        first = h3.bootstrap_percentile_interval(
            accepted
        )

        second = h3.bootstrap_percentile_interval(
            rejected
        )

        self.assertEqual(first["status"], "ok")

        self.assertEqual(
            second["status"],
            "insufficient_valid_draws",
        )

        self.assertTrue(np.isnan(second["ci_lower"]))
        self.assertTrue(np.isnan(second["ci_upper"]))


class H3BootstrapContrastTests(unittest.TestCase):

    def setUp(self):

        self.frame = descriptive_sample()

    @staticmethod
    def statistics(frame, value_column, group_column):

        means = frame.groupby(
            group_column
        )[value_column].mean()

        low = means.get("Low", np.nan)
        medium = means.get("Medium", np.nan)
        high = means.get("High", np.nan)

        return {
            "Low_mean": low,
            "Medium_mean": medium,
            "High_mean": high,
            "Medium_minus_Low": medium - low,
            "High_minus_Low": high - low,
            "High_minus_Medium": high - medium,
        }

    def test_descriptive_point_estimates(self):

        summary, _ = h3.bootstrap_descriptive_contrasts(
            self.frame,
            "D_SD",
            n_bootstrap=200,
            seed=42,
        )

        expected = {
            "Low_mean": 2.5,
            "Medium_mean": 5.5,
            "High_mean": 9.5,
            "Medium_minus_Low": 3.,
            "High_minus_Low": 7.,
            "High_minus_Medium": 4.,
        }

        for row in summary.itertuples():

            self.assertAlmostEqual(
                row.point_estimate,
                expected[row.statistic],
            )

        self.assertTrue(summary.cluster_adjusted.all())
        self.assertFalse(summary.thresholds_refitted.any())

    def test_descriptive_independent_resampling(self):

        summary, actual = h3.bootstrap_descriptive_contrasts(
            self.frame,
            "D_SD",
            n_bootstrap=200,
            seed=42,
        )

        groups, draws = h3.make_source_group_draws(
            self.frame.source_record_group,
            n_bootstrap=200,
            seed=42,
        )

        expected = []

        for draw in draws:

            expanded = pd.concat([
                self.frame[
                    self.frame.source_record_group.eq(group)
                ]
                for group in np.repeat(groups, draw)
            ], ignore_index=True)

            expected.append(
                self.statistics(
                    expanded,
                    "D_SD",
                    "missingness_group",
                )
            )

        expected = pd.DataFrame(expected)

        for column in expected.columns:

            np.testing.assert_allclose(
                actual[column],
                expected[column],
                atol=1e-12,
                rtol=0,
                equal_nan=True,
            )

        for row in summary.itertuples():

            if row.status == "ok":

                values = expected[row.statistic]
                values = values[np.isfinite(values)]

                np.testing.assert_allclose(
                    [row.ci_lower, row.ci_upper],
                    np.quantile(values, [.025, .975]),
                    atol=1e-12,
                    rtol=0,
                )

    def test_descriptive_reproducibility(self):

        first, draws1 = h3.bootstrap_descriptive_contrasts(
            self.frame, "D_SD", n_bootstrap=200, seed=42
        )

        second, draws2 = h3.bootstrap_descriptive_contrasts(
            self.frame.sample(frac=1, random_state=99),
            "D_SD",
            n_bootstrap=200,
            seed=42,
        )

        pd.testing.assert_frame_equal(
            first, second,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )

        pd.testing.assert_frame_equal(
            draws1, draws2,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )

    def test_missing_stratum(self):

        frame = self.frame[
            self.frame.missingness_group.ne("High")
        ]

        summary, draws = h3.bootstrap_descriptive_contrasts(
            frame, "D_SD", n_bootstrap=200, seed=42
        )

        for name in (
            "High_mean",
            "High_minus_Low",
            "High_minus_Medium",
        ):

            row = summary.set_index("statistic").loc[name]

            self.assertEqual(
                row.status,
                "insufficient_valid_draws",
            )

            self.assertTrue(np.isnan(row.ci_lower))
            self.assertTrue(draws[name].isna().all())

    def test_fixed_stratum_equivalence(self):

        errors = synthetic_heldout_errors()

        descriptive = h3.aggregate_segment_errors(
            errors, scope="descriptive"
        )

        train_only = h3.aggregate_segment_errors(
            errors, scope="train_only"
        )

        a, x = h3.bootstrap_descriptive_contrasts(
            descriptive,
            "segment_mae",
            n_bootstrap=200,
            seed=42,
        )

        b, y = h3.bootstrap_train_only_contrasts(
            train_only,
            n_bootstrap=200,
            seed=42,
        )

        np.testing.assert_allclose(
            x.to_numpy(),
            y.to_numpy(),
            atol=1e-12,
            rtol=0,
        )

        for column in (
            "point_estimate",
            "ci_lower",
            "ci_upper",
            "bootstrap_mean",
            "bootstrap_std",
        ):

            np.testing.assert_allclose(
                a[column], b[column],
                atol=1e-12,
                rtol=0,
            )

    def test_changing_stratum_independent_resampling(self):

        errors = synthetic_heldout_errors()

        mask = (
            errors.sequence_id.mod(4).eq(0)
            & errors.repeat.eq(2)
        )

        errors.loc[mask, "train_only_group"] = (
            errors.loc[mask, "train_only_group"].map({
                "Low": "Medium",
                "Medium": "High",
                "High": "Low",
            })
        )

        aggregated = h3.aggregate_segment_errors(
            errors, scope="train_only"
        )

        summary, actual = h3.bootstrap_train_only_contrasts(
            aggregated,
            n_bootstrap=200,
            seed=42,
        )

        expected_point = self.statistics(
            errors,
            "absolute_error",
            "train_only_group",
        )

        for row in summary.itertuples():

            self.assertAlmostEqual(
                row.point_estimate,
                expected_point[row.statistic],
            )

        groups, draws = h3.make_source_group_draws(
            errors.source_record_group,
            n_bootstrap=200,
            seed=42,
        )

        expected = []

        for draw in draws:

            expanded = pd.concat([
                errors[
                    errors.source_record_group.eq(group)
                ]
                for group in np.repeat(groups, draw)
            ], ignore_index=True)

            expected.append(
                self.statistics(
                    expanded,
                    "absolute_error",
                    "train_only_group",
                )
            )

        expected = pd.DataFrame(expected)

        for column in expected.columns:

            np.testing.assert_allclose(
                actual[column],
                expected[column],
                atol=1e-12,
                rtol=0,
                equal_nan=True,
            )

        for row in summary.itertuples():

            if row.status == "ok":

                values = expected[row.statistic]
                values = values[np.isfinite(values)]

                np.testing.assert_allclose(
                    [row.ci_lower, row.ci_upper],
                    np.quantile(values, [.025, .975]),
                    atol=1e-12,
                    rtol=0,
                )

        self.assertTrue(summary.cluster_adjusted.all())
        self.assertFalse(summary.thresholds_refitted.any())

        self.assertTrue(
            summary.weighting.eq(
                "equal_heldout_prediction"
            ).all()
        )

    def test_invalid_train_only_inputs(self):

        frame = h3.aggregate_segment_errors(
            synthetic_heldout_errors(),
            scope="train_only",
        )

        invalid = [
            frame.iloc[:0],
            pd.concat([frame, frame.iloc[[0]]]),
            frame.assign(segment_mae=-1.),
            frame.assign(segment_mae=np.nan),
            frame.assign(prediction_count=0),
            frame.assign(prediction_count=2),
            frame.assign(
                threshold_scope="full_dataset_descriptive"
            ),
            frame.assign(missingness_group="Unknown"),
        ]

        for sample in invalid:

            with self.assertRaises(ValueError):

                h3.bootstrap_train_only_contrasts(
                    sample,
                    n_bootstrap=200,
                    seed=42,
                )


class H3NumericalRegressionTests(unittest.TestCase):

    def test_full_size_bootstrap_without_runtime_warnings(self):

        rng = np.random.default_rng(123)

        n_groups = 1357

        frame = pd.DataFrame({
            "sequence_id": np.arange(1, n_groups * 3 + 1),
            "source_record_group": np.repeat(
                np.arange(n_groups), 3
            ),
            "missingness_group": np.tile(
                ["Low", "Medium", "High"],
                n_groups,
            ),
            "segment_mae": rng.uniform(
                .1, 10, size=n_groups * 3
            ),
            "threshold_scope": "full_dataset_descriptive",
        })

        train_only = frame.assign(
            scenario="A",
            reader="",
            model="RF",
            target="D_SD",
            prediction_count=3,
            repeat_count=3,
            threshold_scope="outer_train_only",
        )

        with warnings.catch_warnings():

            warnings.simplefilter("error", RuntimeWarning)

            with np.errstate(all="raise"):

                a, x = h3.bootstrap_descriptive_contrasts(
                    frame,
                    "segment_mae",
                    n_bootstrap=2000,
                    seed=42,
                )

                b, y = h3.bootstrap_train_only_contrasts(
                    train_only,
                    n_bootstrap=2000,
                    seed=42,
                )

        self.assertTrue(a.status.eq("ok").all())
        self.assertTrue(b.status.eq("ok").all())

        self.assertTrue(a.n_valid.eq(2000).all())
        self.assertTrue(b.n_valid.eq(2000).all())

        self.assertTrue(np.isfinite(x.to_numpy()).all())
        self.assertTrue(np.isfinite(y.to_numpy()).all())

        np.testing.assert_allclose(
            x.to_numpy(),
            y.to_numpy(),
            atol=1e-12,
            rtol=1e-12,
        )

        groups, draws = h3.make_source_group_draws(
            frame.source_record_group,
            n_bootstrap=2000,
            seed=42,
        )

        values = frame.segment_mae.to_numpy().reshape(
            n_groups, 3
        )

        expected = np.stack([
            np.average(values, weights=draw, axis=0)
            for draw in draws
        ])

        np.testing.assert_allclose(
            x[["Low_mean", "Medium_mean", "High_mean"]],
            expected,
            atol=1e-12,
            rtol=1e-12,
        )


if __name__ == "__main__":
    unittest.main()
