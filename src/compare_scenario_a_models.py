from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "reports/scenario_a_model_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)

SOURCES = [
    ROOT / "results/stage-6-full-grid/fold_metrics.csv",
    ROOT / "results/2026-12-16/ceyda-rf-scenario-a/fold_metrics.csv",
    ROOT / "results/2026-12-16/ceyda-cnn-scenario-a/fold_metrics.csv"
]

KEYS = ["repeat", "outer_fold"]

METRICS = [
    "mae",
    "rmse",
    "spearman",
    "pr_auc_ap"
]

COLUMNS = [
    "scenario",
    "target",
    "model",
    "repeat",
    "outer_fold",
    "seed",
    "train_size",
    "test_size",
    "cutoff",
    *METRICS
]

EXPECTED_MODELS = {
    "K0", "K1", "K2", "K3",
    "M1", "RF", "CNN"
}

EXPECTED_FOLDS = {
    (r, f)
    for r in range(1, 4)
    for f in range(1, 6)
}


# --------------------------------------------------
# 1. Load and validate results
# --------------------------------------------------

combined = pd.concat(
    [
        pd.read_csv(path)[COLUMNS]
        for path in SOURCES
    ],
    ignore_index=True
)

assert len(combined) == 105
assert set(combined["model"]) == EXPECTED_MODELS

assert combined["scenario"].eq("A").all()
assert combined["target"].eq("D_SD").all()

assert not combined.duplicated(
    ["model"] + KEYS
).any()

assert combined.groupby(
    "model"
).size().eq(15).all()

reference = combined[
    combined["model"].eq("M1")
].sort_values(KEYS).reset_index(drop=True)

for model, group in combined.groupby("model"):

    assert set(
        group[KEYS].itertuples(
            index=False, name=None
        )
    ) == EXPECTED_FOLDS

    group = group.sort_values(
        KEYS
    ).reset_index(drop=True)

    for column in [
        "repeat",
        "outer_fold",
        "seed",
        "train_size",
        "test_size"
    ]:

        np.testing.assert_array_equal(
            group[column],
            reference[column]
        )

    np.testing.assert_allclose(
        group["cutoff"],
        reference["cutoff"],
        rtol=0,
        atol=1e-9
    )

for column in ["mae", "rmse", "pr_auc_ap"]:

    assert np.isfinite(combined[column]).all()
    assert combined[column].ge(0).all()

assert combined["pr_auc_ap"].le(1).all()

assert (
    combined["rmse"] + 1e-10
    >= combined["mae"]
).all()

assert combined.loc[
    combined["model"].eq("K0"),
    "spearman"
].isna().all()

valid_spearman = combined.loc[
    combined["model"].ne("K0"),
    "spearman"
]

assert np.isfinite(valid_spearman).all()
assert valid_spearman.between(-1, 1).all()

combined = combined.sort_values(
    ["model", "repeat", "outer_fold"]
).reset_index(drop=True)

print("Input and fold validation: PASS")


# --------------------------------------------------
# 2. Numerical model summary
# --------------------------------------------------

summary = combined.groupby("model")[
    METRICS
].agg(["mean", "std", "count"])

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index().sort_values(
    "mae_mean"
).reset_index(drop=True)

assert len(summary) == 7

print("Model performance summary: PASS")


# --------------------------------------------------
# 3. Publication-style table
# --------------------------------------------------

table_rows = []

for row in summary.itertuples(index=False):

    result = {"model": row.model}

    for metric in METRICS:

        mean = getattr(row, f"{metric}_mean")
        std = getattr(row, f"{metric}_std")

        result[metric] = (
            "Undefined"
            if pd.isna(mean)
            else f"{mean:.4f} ± {std:.4f}"
        )

    table_rows.append(result)

publication_table = pd.DataFrame(table_rows)

print("Publication-style table: PASS")


# --------------------------------------------------
# 4. Paired fold comparisons
# --------------------------------------------------

COMPARISONS = [
    ("RF", "M1"),
    ("RF", "K1"),
    ("RF", "K2"),
    ("CNN", "M1"),
    ("CNN", "K1"),
    ("CNN", "K2"),
    ("RF", "CNN")
]

paired_rows = []

for model_a, model_b in COMPARISONS:

    a = combined[
        combined["model"].eq(model_a)
    ]

    b = combined[
        combined["model"].eq(model_b)
    ]

    paired = a.merge(
        b,
        on=KEYS,
        suffixes=("_a", "_b"),
        validate="one_to_one"
    )

    assert len(paired) == 15

    for metric in METRICS:

        values_a = paired[f"{metric}_a"]
        values_b = paired[f"{metric}_b"]

        difference = values_a - values_b

        assert np.isfinite(difference).all()

        if metric in ["mae", "rmse"]:

            wins = int(difference.lt(0).sum())
            losses = int(difference.gt(0).sum())

            relative_improvement = (
                100
                * (values_b.mean() - values_a.mean())
                / values_b.mean()
            )

        else:

            wins = int(difference.gt(0).sum())
            losses = int(difference.lt(0).sum())

            relative_improvement = np.nan

        ties = int(difference.eq(0).sum())

        assert wins + losses + ties == 15

        paired_rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "metric": metric,
            "fold_count": len(paired),
            "model_a_mean": values_a.mean(),
            "model_b_mean": values_b.mean(),
            "mean_difference_a_minus_b": difference.mean(),
            "std_difference": difference.std(ddof=1),
            "median_difference": difference.median(),
            "min_difference": difference.min(),
            "max_difference": difference.max(),
            "model_a_wins": wins,
            "model_a_losses": losses,
            "ties": ties,
            "win_percentage": 100 * wins / len(paired),
            "relative_error_reduction_pct": relative_improvement
        })

paired_summary = pd.DataFrame(paired_rows)

assert len(paired_summary) == 28

print("Paired fold comparisons: PASS")


# --------------------------------------------------
# 5. Model rankings by metric
# --------------------------------------------------

ranking_rows = []

for metric in METRICS:

    column = f"{metric}_mean"

    ranked = summary[
        ["model", column]
    ].dropna().copy()

    ranked["rank"] = ranked[column].rank(
        method="min",
        ascending=metric in ["mae", "rmse"]
    ).astype(int)

    ranked = ranked.sort_values("rank")

    for row in ranked.itertuples(index=False):

        ranking_rows.append({
            "metric": metric,
            "model": row.model,
            "rank": row.rank,
            "mean_value": getattr(row, column)
        })

rankings = pd.DataFrame(ranking_rows)

assert len(rankings) == 27

print("Metric rankings: PASS")


# --------------------------------------------------
# 6. Save outputs
# --------------------------------------------------

tables = {
    "combined_fold_metrics.csv": combined,
    "model_performance_summary.csv": summary,
    "model_comparison_table.csv": publication_table,
    "paired_model_comparisons.csv": paired_summary,
    "model_metric_rankings.csv": rankings
}

for name, df in tables.items():

    path = OUTPUT / name

    df.to_csv(path, index=False)

    assert path.stat().st_size > 0

    print(name, df.shape)

assert len(list(OUTPUT.glob("*.csv"))) == 5

print("\n--- PUBLICATION TABLE ---")

print(publication_table.to_string(index=False))

print("\n--- METRIC RANKINGS ---")

print(rankings.to_string(index=False))

print("\nSCENARIO A COMPARISON ARTIFACTS: PASS")
