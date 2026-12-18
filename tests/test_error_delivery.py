"""Verify the published RF error examples against the Scenario A handoff."""
import hashlib
import json
import unittest
from pathlib import Path

import pandas as pd

from src import error_analysis as errors

ROOT = Path(__file__).resolve().parents[1]
RUN = "rf-scenario-a-budget-20"
REPORT = ROOT / "reports/error_analysis" / RUN
REVIEW = ROOT / "reports/error_analysis_review" / RUN
PREDICTIONS = ROOT / "results/2026-12-16/ceyda-rf-scenario-a/predictions.csv.gz"
CATEGORIES = {"missed_high", "false_alarm"}


def published_bytes(path):
    data = path.read_bytes()
    # Restore LF for Git text checkouts. Never normalize binary figures.
    return data.replace(b"\r\n", b"\n") if path.suffix == ".csv" else data


class ErrorDeliveryTests(unittest.TestCase):
    def test_artifacts(self):
        manifest = json.loads((REPORT / "manifest.json").read_text(encoding="utf-8"))
        checks = REPORT / "artifact_checksums.csv"
        self.assertEqual(hashlib.sha256(published_bytes(checks)).hexdigest(),
                         manifest["artifact_checksums_sha256"])
        self.assertEqual(hashlib.sha256(PREDICTIONS.read_bytes()).hexdigest(),
                         manifest["inputs"]["predictions"]["sha256"])
        self.assertEqual((manifest["model"], manifest["scenario"], manifest["budget_pct"]),
                         ("RF", "A", 20))
        self.assertEqual(manifest["status"], "completed")
        self.assertFalse(manifest["model_retraining"])
        self.assertFalse(manifest["clinical_diagnosis"])
        files = pd.read_csv(checks).set_index("path", verify_integrity=True)
        self.assertEqual(len(files), 88)
        self.assertEqual(len(files), manifest["artifact_count"])
        expected = {"figures/figure5.png", "figures/figure5.pdf"}
        for row in pd.read_csv(REPORT / "selected_examples.csv").itertuples():
            stem = f"figures/{row.example_type}/{row.example_rank:02d}_segment_{row.sequence_id}"
            expected.update([stem + ".png", stem + ".pdf"])
        self.assertEqual(expected, {name for name in files.index if name.startswith("figures/")})
        for name, row in files.iterrows():
            with self.subTest(artifact=name):
                data = published_bytes(REPORT / name)
                self.assertEqual(len(data), row["bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), row.sha256)

    def test_rebuild_selection(self):
        pred, segments, folds, features = errors.load_error_inputs(PREDICTIONS, "RF", "A", "", 20)
        records = errors.build_error_records(pred, segments, folds, 20)
        summary = errors.aggregate_selection_errors(records)
        examples = errors.attach_signal_quality(errors.select_error_examples(summary), features)
        details = errors.build_example_details(examples, records)
        tables = {
            "error_records": records,
            "fold_error_summary": errors.summarize_fold_errors(records),
            "segment_error_summary": summary,
            "selected_examples": examples,
            "example_repeat_details": details,
            "selection_summary": errors.build_selection_summary(examples),
        }
        for name, actual in tables.items():
            with self.subTest(table=name):
                saved = pd.read_csv(REPORT / f"{name}.csv", keep_default_na=False)
                pd.testing.assert_frame_equal(actual.reset_index(drop=True), saved,
                                              check_dtype=False, atol=1e-10, rtol=0)
        self.assertEqual(records.error_type.value_counts().to_dict(),
                         dict(true_positive=1873, missed_high=343, false_alarm=343, true_negative=8544))
        counts = records.groupby(["repeat", "outer_fold", "error_type"]).size().unstack(fill_value=0)
        self.assertEqual(len(counts), 15)
        selected = counts.true_positive + counts.false_alarm
        pd.testing.assert_series_equal(selected, counts.sum(axis=1) // 5, check_names=False)
        recall = counts.true_positive / (counts.true_positive + counts.missed_high)
        precision = counts.true_positive / selected
        self.assertAlmostEqual(recall.mean(), .847175, places=6)
        self.assertAlmostEqual(precision.mean(), .844570, places=6)
        self.assertEqual(examples.sequence_id.nunique(), 40)
        self.assertEqual(examples.source_record_group.nunique(), 39)
        self.assertEqual(examples.groupby("example_type").source_record_group.nunique().to_dict(),
                         {kind: 20 for kind in CATEGORIES})
        self.assertEqual(len(details), 120)
        self.assertTrue(details.error_type.eq(details.example_type).all())
        self.assertTrue(details.groupby("sequence_id").repeat.nunique().eq(3).all())

    def test_review_matches_selected_cases(self):
        cases = pd.read_csv(REVIEW / "individual_case_review.csv")
        examples = pd.read_csv(REPORT / "selected_examples.csv")
        pd.testing.assert_frame_equal(
            cases[examples.columns].set_index("sequence_id", verify_integrity=True).sort_index(),
            examples.set_index("sequence_id", verify_integrity=True).sort_index(),
            atol=1e-10, rtol=0,
        )
        self.assertFalse(cases.clinical_diagnosis.any())
        annotations = ["fhr_visual_observation", "ua_visual_observation", "afm_visual_observation"]
        self.assertTrue(cases[annotations].notna().all().all())
        stats = pd.read_csv(REVIEW / "error_pattern_summary.csv")
        metrics = stats.metric.unique()
        self.assertEqual(len(metrics), 14)
        self.assertEqual(set(zip(stats.example_type, stats.metric)),
                         {(kind, metric) for kind in CATEGORIES for metric in metrics})
        self.assertEqual(len(stats), 28)
        for row in stats.itertuples():
            with self.subTest(category=row.example_type, metric=row.metric):
                values = cases.loc[cases.example_type == row.example_type, row.metric]
                self.assertEqual(len(values), row.n_segments)
                self.assertEqual(values.count(), row.n_valid)
                for statistic in ("mean", "median", "std", "min", "max"):
                    self.assertAlmostEqual(values.agg(statistic), getattr(row, statistic), delta=1e-10)
