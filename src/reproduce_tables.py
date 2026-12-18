"""Rebuild the main tables from tracked predictions in a fresh destination."""
import argparse
from pathlib import Path

import pandas as pd

from . import stage7_report, turn5_reconcile, turn5_table


def compare_csv(actual, published):
    """Ignore CSV serialization differences, keeping row and column order strict."""
    try:
        pd.testing.assert_frame_equal(
            pd.read_csv(actual, float_precision="round_trip"),
            pd.read_csv(published, float_precision="round_trip"),
            check_exact=False, rtol=0, atol=1e-10,
        )
    except AssertionError as error:
        raise AssertionError(f"Mismatch in {published}: {error}") from error


def compare_text(actual, published):
    if actual.read_text(encoding="utf-8") != published.read_text(encoding="utf-8"):
        raise ValueError(f"Mismatch in {published}")


def replay(output):
    output.mkdir(parents=True, exist_ok=False)
    models = output / "models"
    stage7_report.build(stage7_report.OUT, models, turn4=True)
    compare_text(models / "table2.md", stage7_report.REPORT / "table2.md")
    csv_files = sorted(models.rglob("*.csv")) + sorted(models.rglob("*.csv.gz"))
    for actual in csv_files:
        compare_csv(actual, stage7_report.REPORT / actual.relative_to(models))
    print(f"Table 2 and {len(csv_files)} supporting tables matched.", flush=True)

    # The descriptive run records its own provenance. Keep it separate from the final table.
    preview = output / "budget-preview"
    turn5_table.build(preview)
    for name in ("fold_check.csv", "point_estimates.csv"):
        compare_csv(preview / name, turn5_table.OUTPUT / name)
    # Reconcile the verified published estimates with the team's stored paired draws.
    table = turn5_reconcile.render(*turn5_reconcile.reconcile())
    (output / "table3.md").write_text(table, encoding="utf-8")
    compare_text(output / "table3.md", turn5_table.OUTPUT / "table3.md")
    print("Table 3, fold metrics, paired comparisons and final figure data matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the replay")
    replay(parser.parse_args().output)
