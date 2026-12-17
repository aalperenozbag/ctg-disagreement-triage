"""Regenerate S1 and budget handoffs from the frozen Stage 7 predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .split_data import validate_folds
from .stage7_report import REPORT, collect
from .stage7_table import MATCH, budget_inputs, reference
from .stage7_xgb import (
    FOLD, FOLDS_PATH, OUT, SCORES, TARGETS_PATH, s1_score, verify_input_hashes,
)


def refresh(output):
    verify_input_hashes()
    manifest = json.loads((OUT / "run.json").read_text())
    if manifest["pilot"] or not manifest["complete"]:
        raise ValueError("Expected a complete Stage 7 run")
    folds = pd.read_csv(FOLDS_PATH, dtype={"inner_fold": "Int64"})
    targets = pd.read_csv(TARGETS_PATH)
    validate_folds(folds, targets)
    output.mkdir(parents=True, exist_ok=False)
    run, report = output / OUT.name, output / REPORT.name
    run.mkdir()
    report.mkdir()
    compression = {"method": "gzip", "mtime": 0}
    for reader in ["", *SCORES]:
        label = f"B-{reader}" if reader else "A"
        expected = reference(folds, targets, reader)
        centers = expected.groupby(FOLD).s1_center.first()
        if not reader:
            centers.to_csv(report / "s1_centers.csv", lineterminator="\n")
        (run / label).mkdir()
        (report / label).mkdir()
        original = OUT / label / "predictions.csv.gz"
        # Preserve the serialized precision of every frozen prediction.
        raw = pd.read_csv(original, dtype=str, keep_default_na=False)
        keys = pd.MultiIndex.from_frame(raw[FOLD].astype(int))
        center = centers.reindex(keys).to_numpy()
        raw["S1"] = s1_score(raw.predicted_doctoravg.astype(float), center)
        raw.to_csv(run / label / original.name, index=False, compression=compression,
                   lineterminator="\n")
        models, sources, _ = collect(run, None, reader, expected, folds, targets)
        handoff = budget_inputs(models["XGBoost"], models["Ridge_Raters"], targets, reader)
        handoff["S5_source"] = sources["Ridge_Raters"]
        previous = pd.read_csv(REPORT / label / "budget_inputs.csv.gz", float_precision="round_trip")
        pd.testing.assert_frame_equal(previous[MATCH], handoff[MATCH])
        unchanged = previous.columns.difference(["S1", "S1_rank"])
        pd.testing.assert_frame_equal(previous[unchanged], handoff[unchanged], check_exact=True)
        handoff.to_csv(report / label / "budget_inputs.csv.gz", index=False,
                       compression=compression, lineterminator="\n")
        print(label, len(handoff), "rows,", np.count_nonzero(previous.S1_rank != handoff.S1_rank),
              "changed ranks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh staging directory")
    refresh(parser.parse_args().output)
