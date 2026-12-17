"""Regression checks for the Turn 5 integration."""
import unittest
from unittest.mock import patch

import src.turn5_reconcile as integration

import numpy as np
import pandas as pd

from src.turn5_reconcile import OUT, compare, holm, reconcile, render


class ReconciliationTests(unittest.TestCase):
    def test_holm_restores_order_and_enforces_monotonicity(self):
        np.testing.assert_allclose(holm([.02, .01, .011, .95]), [.04, .04, .04, .95])

    def test_mismatched_and_duplicate_rows_fail(self):
        data = pd.DataFrame({"key": [1], "value": [0.2]})
        with self.assertRaises(AssertionError):
            compare(data, data.assign(value=.21), ["key"], ["value"])
        with self.assertRaises(ValueError):
            compare(data, pd.concat([data, data]), ["key"], ["value"])

    def test_detects_permutation_baseline_in_final_plot(self):
        read = integration.read_results

        def swapped_baseline(path):
            frame = read(path)
            if path.name == "plot_data.csv":
                frame["plot_estimate"] = frame.estimate
            return frame

        with patch.object(integration, "read_results", swapped_baseline):
            with self.assertRaisesRegex(AssertionError, "plot_estimate"):
                reconcile()

    def test_reproduce_published_table(self):
        summary, pairs = reconcile()
        assert len(summary) == 210
        assert len(pairs) == 120
        assert render(summary, pairs) == (OUT / "table3.md").read_text(encoding="utf-8")
