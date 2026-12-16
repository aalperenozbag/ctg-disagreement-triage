"""Validate Scenario A RF/CNN predictions and compute
source-group bootstrap confidence intervals using
the shared Stage 7 reporting infrastructure.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.stage7_report import read_models
from src.stage7_table import reference, summarize, intervals
from src.stage7_xgb import (
    TARGETS_PATH,
    load_modeling_inputs,
    verify_input_hashes,
)


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results/2026-12-16"

OUTPUT = ROOT / "reports/scenario_a_model_comparison"

DRAWS = 2000

METRICS = [
    "mae",
    "rmse",
    "spearman",
    "pr_auc_ap",
]


def main():

    start = time.perf_counter()

    verify_input_hashes()

    _, _, folds = load_modeling_inputs()

    targets = pd.read_csv(TARGETS_PATH)

    expected = reference(folds, targets, "")

    assert len(expected) == 11103
    assert expected.sequence_id.nunique() == 3701
    assert expected.source_record_group.nunique() == 1357

    files = [
        RESULTS / "ceyda-rf-scenario-a/predictions.csv.gz",
        RESULTS / "ceyda-cnn-scenario-a/predictions.csv.gz",
    ]

    models = read_models(files, "", expected)

    assert set(models) == {"RF", "CNN"}

    results = []
    all_scores = []

    for name, predictions in sorted(models.items()):

        print(f"\n--- {name}: BOOTSTRAP ANALYSIS ---")

        assert len(predictions) == 11103

        scores, boot = summarize(
            predictions,
            draws=DRAWS,
        )

        assert len(scores) == 15
        assert boot.shape == (DRAWS, 4)

        saved = pd.read_csv(
            RESULTS
            / f"ceyda-{name.lower()}-scenario-a"
            / "fold_metrics.csv"
        )

        matched = scores.merge(
            saved,
            on=["repeat", "outer_fold"],
            suffixes=("", "_saved"),
            validate="1:1",
        )

        assert len(matched) == 15

        for metric in METRICS:

            np.testing.assert_allclose(
                matched[metric],
                matched[metric + "_saved"],
                rtol=1e-8,
                atol=1e-8,
            )

        print("Saved fold metrics: PASS")

        summary = intervals(scores, boot)

        for metric in METRICS:

            assert summary[metric + "_valid"] == DRAWS

            mean = summary[metric + "_mean"]
            sd = summary[metric + "_sd"]
            low = summary[metric + "_low"]
            high = summary[metric + "_high"]

            assert np.isfinite(
                [mean, sd, low, high]
            ).all()

            assert low <= high

            print(
                f"{metric}: "
                f"{mean:.6f} +/- {sd:.6f} "
                f"95% CI [{low:.6f}, {high:.6f}]"
            )

        results.append({
            "model": name,
            "source": "team",
            "folds": len(scores),
            **summary,
        })

        all_scores.append(
            scores.assign(model=name)
        )

        print(f"{name} TABLE 2 VALIDATION: PASS")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        OUTPUT / "table2_rf_cnn.csv",
        index=False,
    )

    pd.concat(
        all_scores,
        ignore_index=True,
    ).to_csv(
        OUTPUT / "validated_metrics_rf_cnn.csv",
        index=False,
    )

    print("\n--- FINAL VALIDATION ---")
    print("Models:", len(results))
    print("Validated folds:", sum(len(s) for s in all_scores))
    print("Output directory:", OUTPUT)
    print("Elapsed seconds:",
          round(time.perf_counter() - start, 2))

    print("\nSCENARIO A TABLE 2 VALIDATION: PASS")


if __name__ == "__main__":
    main()
