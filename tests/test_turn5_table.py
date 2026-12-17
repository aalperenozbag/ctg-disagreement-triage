import unittest

import numpy as np
import pandas as pd

from src.budget_metrics import BUDGETS, at_k, budget_to_k
from src.turn5_table import (
    FOLD, METRICS, OUTPUT, REPORT, SCORES, STRATEGIES, evaluate_fold, summarize,
)


class Turn5TableTests(unittest.TestCase):
    def test_folds_match_shared_metrics(self):
        results = pd.read_csv(OUTPUT / "fold_check.csv").set_index(
            ["rotation", *FOLD, "budget_pct", "strategy"])
        self.assertEqual(len(results), 2520)
        for reader in ["", *SCORES]:
            path = REPORT / (f"B-{reader}" if reader else "A")
            frame = pd.read_csv(path / "budget_inputs.csv.gz", float_precision="round_trip")
            for (repeat, fold), part in frame.groupby(FOLD):
                for b in BUDGETS:
                    k = budget_to_k(len(part), b)
                    for name in STRATEGIES[1:]:
                        ref = at_k(part.D_high, part[name], part.sequence_id, k, part.oracle)
                        row = results.loc[(reader or "A", repeat, fold, b, name)]
                        for key, value in ref.items():
                            self.assertAlmostEqual(row[key], value)

    def test_random_expectation_matches_explicit_permutations(self):
        frame = pd.read_csv(REPORT / "A/budget_inputs.csv.gz", float_precision="round_trip")
        part = frame.query("repeat == 1 and outer_fold == 1")
        rng = np.random.default_rng([42, 1, 1])
        orders = np.array([np.argsort(rng.permutation(len(part))) for _ in range(1000)])
        for row in evaluate_fold(part):
            if row["strategy"] != "S0":
                continue
            chosen = orders[:, :row["k"]]
            hits = part.D_high.to_numpy()[chosen].sum(axis=1)
            self.assertAlmostEqual(row["recall_at_k"], (hits / part.D_high.sum()).mean())
            self.assertAlmostEqual(row["precision_at_k"], (hits / row["k"]).mean())
            self.assertAlmostEqual(row["mean_selected_disagreement"], part.oracle.to_numpy()[chosen].mean())

    def test_reader_average_and_missing_partition(self):
        records = pd.read_csv(OUTPUT / "fold_check.csv")
        estimates = summarize(records)
        self.assertEqual(len(estimates), 210)
        for (_, _), part in estimates.groupby(["budget_pct", "strategy"]):
            mean = part[part.rotation == "B-mean"][METRICS].iloc[0]
            expected = part[part.rotation.isin(SCORES)][METRICS].mean()
            np.testing.assert_allclose(mean, expected)
        with self.assertRaises(ValueError):
            summarize(records.iloc[1:])
        with self.assertRaises(ValueError):
            summarize(pd.concat([records, records.iloc[:1]]))

    def test_no_positives_and_bad_rank(self):
        frame = pd.read_csv(REPORT / "A/budget_inputs.csv.gz", float_precision="round_trip")
        part = frame.query("repeat == 1 and outer_fold == 1").assign(D_high=0)
        for row in evaluate_fold(part):
            self.assertTrue(np.isnan(row["recall_at_k"]))
            self.assertEqual(row["precision_at_k"], 0)
        with self.assertRaises(AssertionError):
            list(evaluate_fold(part.assign(S1_rank=1)))

    def test_zero_baseline_ratio_undefined(self):
        records = pd.read_csv(OUTPUT / "fold_check.csv")
        records.loc[records.strategy == "S0", "recall_at_k"] = 0
        self.assertTrue(summarize(records).recall_ratio.isna().all())
