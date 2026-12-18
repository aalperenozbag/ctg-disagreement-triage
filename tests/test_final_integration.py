"""Check published settings, sensitivity outputs and channel ablation against the shared folds."""
import hashlib
import json
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.evaluation_metrics import score_predictions
from src.reproduce_tables import compare_csv, compare_text, replay
from src.stage7_table import reference, validate
from src.stage7_xgb import FOLD, OUT, ROOT, SCORES, TARGETS_PATH


class IntegrationTests(unittest.TestCase):
    def test_replay_preserves_existing_output(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            sentinel = folder / "table3.md"
            sentinel.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                replay(folder)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "existing")

    def test_mismatch_detection(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.csv", Path(tmp) / "b.csv"
            a.write_bytes(b"score\n0.125\n")
            b.write_bytes(b"score\r\n0.125\r\n")
            compare_csv(a, b)
            compare_text(a, b)
            b.write_bytes(b"score\n0.126\n")
            with self.assertRaises(AssertionError):
                compare_csv(a, b)
            with self.assertRaises(ValueError):
                compare_text(a, b)

    def test_stage7_settings(self):
        config = json.loads((ROOT / "config/feasibility.json").read_text())
        run = json.loads((OUT / "run.json").read_text())
        self.assertEqual(config, run["config"])
        self.assertTrue(run["complete"])
        self.assertFalse(run["pilot"])
        self.assertEqual(config["high_quantile"], .8)
        self.assertEqual(len(set(config["feature_columns"])), 90)
        self.assertEqual(len(config["feature_columns"]), 90)

    def test_sensitivity_files(self):
        for name, count in (("h4", 7), ("range", 7), ("threshold", 4), ("budget-sensitivity", 5)):
            folder = ROOT / "results/2026-12-17" / f"mine-{name}"
            files = json.loads((folder / "run.json").read_text())["files"]
            self.assertEqual(len(files), count)
            for filename, digest in files.items():
                with self.subTest(analysis=name, file=filename):
                    raw = (folder / filename).read_bytes()
                    candidates = [raw]
                    if filename.endswith(".csv"):
                        # The submitting platforms used different CSV line terminators.
                        lf = raw.replace(b"\r\n", b"\n")
                        candidates = [lf, lf.replace(b"\n", b"\r\n")]
                    self.assertIn(digest, [hashlib.sha256(b).hexdigest() for b in candidates])

    def test_sensitivity_estimates(self):
        for name in ("h4", "range", "threshold", "budget-sensitivity"):
            with self.subTest(analysis=name):
                folder = ROOT / "results/2026-12-17" / f"mine-{name}"
                folds = pd.read_csv(folder / "fold_metrics.csv")
                budget = name == "budget-sensitivity"
                summary = pd.read_csv(folder / ("budget_summary.csv" if budget else "model_summary.csv"))
                keys = ["target"] if name == "h4" else ["target", "model", "upper_pct"]
                if budget:
                    keys = ["definition", "upper_pct", "target", "rotation", "budget_pct", "strategy"]
                metrics = [metric for metric in summary.metric.unique() if metric in folds]
                self.assertFalse(folds.duplicated(keys + FOLD).any())
                groups = folds.groupby(keys)
                self.assertTrue(groups.size().eq(15).all())
                means = groups[metrics].mean().where(groups[metrics].count() == 15)
                if name == "h4":
                    for metric in ("mae", "rmse"):
                        means[f"{metric}_skill"] = 1 - means[metric] / means[f"mean_baseline_{metric}"]
                if budget:
                    # All reader rotations contribute the same 15 matched folds.
                    readers = means.reset_index().query("rotation != 'A'")
                    readers = readers.assign(rotation="B-reader-mean", target="D_B_reader_mean")
                    reader_groups = readers.groupby(keys)
                    self.assertTrue(reader_groups.size().eq(3).all())
                    pooled = reader_groups[metrics].mean().where(reader_groups[metrics].count() == 3)
                    means = pd.concat([means, pooled])
                actual = means.reset_index().melt(id_vars=keys, var_name="metric", value_name="estimate")
                index = keys + ["metric"]
                pd.testing.assert_series_equal(
                    actual.set_index(index, verify_integrity=True).estimate.sort_index(),
                    summary.set_index(index, verify_integrity=True).estimate.sort_index(),
                    atol=1e-10, rtol=0,
                )

    def test_channel_ablation(self):
        report = ROOT / "reports/channel_ablation_analysis"
        manifest = json.loads((report / "bootstrap_manifest.json").read_text())
        table = pd.read_csv(report / "tables/channel_performance_summary.csv")
        table = table.set_index(["model", "scenario", "condition"], verify_integrity=True)
        self.assertEqual(len(table), 24)
        targets = pd.read_csv(TARGETS_PATH)
        folds = pd.read_csv(ROOT / "results/folds.csv")
        for reader in ["", *SCORES]:
            expected = reference(folds, targets, reader)
            scenario = f"b-{reader}" if reader else "a"
            for model, condition in product(("RF", "CNN"), ("fhr_only", "fhr_ua", "full")):
                key = model, scenario, condition
                with self.subTest(run=key):
                    name = f"{model.lower()}-scenario-{scenario}"
                    if condition == "full":
                        folder = OUT.parent / f"ceyda-{name}"
                    else:
                        folder = ROOT / "results/channel_ablation" / f"{name}-{condition}"
                    path = folder / "predictions.csv.gz"
                    digest = manifest["input_sha256"][path.relative_to(ROOT).as_posix()]
                    self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
                    raw = pd.read_csv(path, float_precision="round_trip")
                    pred = validate(raw, expected, reader)
                    self.assertEqual(set(pred.model), {model})
                    scores = [score_predictions(g.y_true, g.D_high, g.y_pred, y_score=g.y_score)
                              for _, g in pred.groupby(FOLD)]
                    self.assertEqual(len(scores), 15)
                    means = pd.DataFrame(scores).mean(skipna=False)
                    reported = table.loc[key, means.index]
                    for metric in ("mae", "rmse"):
                        self.assertAlmostEqual(means[metric], reported[metric], delta=1e-10)
                    # Parsing nearly tied CSV values can change ranks across platforms.
                    # Require agreement at four decimals as well as a small absolute gap.
                    for metric in ("spearman", "pr_auc_ap"):
                        self.assertAlmostEqual(means[metric], reported[metric], delta=1e-5)
                        self.assertEqual(f"{means[metric]:.4f}", f"{reported[metric]:.4f}")
