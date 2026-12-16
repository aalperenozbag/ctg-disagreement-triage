from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "reports/scenario_a_model_comparison"

summary = pd.read_csv(
    OUTPUT / "model_performance_summary.csv"
)

folds = pd.read_csv(
    OUTPUT / "combined_fold_metrics.csv"
)

paired = pd.read_csv(
    OUTPUT / "paired_model_comparisons.csv"
)

rankings = pd.read_csv(
    OUTPUT / "model_metric_rankings.csv"
)

assert summary.shape == (7, 13)
assert folds.shape == (105, 13)
assert paired.shape == (28, 16)
assert rankings.shape == (27, 4)

MODEL_ORDER = [
    "K0", "K1", "K2", "K3",
    "M1", "RF", "CNN"
]

METRICS = {
    "mae": {
        "label": "MAE",
        "lower": True,
        "filename": "model_mae_comparison.png"
    },
    "rmse": {
        "label": "RMSE",
        "lower": True,
        "filename": "model_rmse_comparison.png"
    },
    "spearman": {
        "label": "Spearman correlation",
        "lower": False,
        "filename": "model_spearman_comparison.png"
    },
    "pr_auc_ap": {
        "label": "Average Precision",
        "lower": False,
        "filename": "model_ap_comparison.png"
    }
}

COLORS = {
    "K0": "#52789C",
    "K1": "#52789C",
    "K2": "#52789C",
    "K3": "#52789C",
    "M1": "#9376B5",
    "RF": "#32936F",
    "CNN": "#32936F"
}

LEGEND = [
    Patch(facecolor="#52789C", label="Reference models"),
    Patch(facecolor="#9376B5", label="M1"),
    Patch(facecolor="#32936F", label="RF and CNN")
]


def save_figure(fig, name):

    fig.tight_layout()

    path = OUTPUT / name

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    assert path.stat().st_size > 0

    print(name, "| SAVED")


# --------------------------------------------------
# 1. Metric comparison helper
# --------------------------------------------------

def plot_metric(ax, metric, compact=False):

    config = METRICS[metric]

    mean_column = f"{metric}_mean"
    std_column = f"{metric}_std"

    ordered = summary.sort_values(
        mean_column,
        ascending=config["lower"],
        na_position="last"
    ).reset_index(drop=True)

    positions = np.arange(len(ordered))

    valid = ordered[mean_column].notna()

    ax.barh(
        positions[valid],
        ordered.loc[valid, mean_column],
        xerr=ordered.loc[valid, std_column],
        color=[
            COLORS[m]
            for m in ordered.loc[valid, "model"]
        ],
        capsize=4,
        height=0.6,
        error_kw={
            "elinewidth": 1.1,
            "capthick": 1.1
        }
    )

    ax.set_yticks(
        positions,
        ordered["model"]
    )

    ax.set_ylim(len(ordered) - 0.5, -0.5)

    upper = (
        ordered[mean_column]
        + ordered[std_column]
    ).max()

    if metric in ["spearman", "pr_auc_ap"]:
        xmax = 1.16
    else:
        xmax = upper * 1.25

    ax.set_xlim(0, xmax)

    for i, row in ordered.iterrows():

        value = row[mean_column]
        std = row[std_column]

        if pd.isna(value):

            ax.text(
                xmax * 0.025,
                i,
                "Undefined",
                va="center",
                fontsize=9,
                color="#666666"
            )

        else:

            ax.text(
                value + std + xmax * 0.015,
                i,
                f"{value:.3f}",
                va="center",
                fontsize=9
            )

    direction = (
        "Lower is better"
        if config["lower"]
        else "Higher is better"
    )

    ax.set_xlabel(
        f"{config['label']} ({direction})"
    )

    ax.set_title(config["label"])

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    if not compact:

        ax.legend(
            handles=LEGEND,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=3,
            fontsize=9,
            frameon=False
        )


# --------------------------------------------------
# 2. Individual metric figures
# --------------------------------------------------

for metric, config in METRICS.items():

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    plot_metric(ax, metric)

    fig.suptitle(
        "Scenario A: Full-Grid Model Comparison\n"
        "Mean and sample SD across 15 outer folds",
        fontsize=14
    )

    save_figure(
        fig,
        config["filename"]
    )


# --------------------------------------------------
# 3. Four-metric overview
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 11)
)

for ax, metric in zip(
    axes.flat,
    METRICS
):

    plot_metric(
        ax,
        metric,
        compact=True
    )

fig.suptitle(
    "Scenario A: Model Performance Overview\n"
    "Mean and sample SD across 15 outer folds",
    fontsize=16
)

fig.legend(
    handles=LEGEND,
    loc="lower center",
    ncol=3
)

fig.tight_layout(
    rect=[0, 0.045, 1, 0.94]
)

path = OUTPUT / "model_performance_overview.png"

fig.savefig(
    path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(path.name, "| SAVED")


# --------------------------------------------------
# 4. Fold-level distributions
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 10)
)

rng = np.random.default_rng(42)

for ax, metric in zip(
    axes.flat,
    METRICS
):

    for i, model in enumerate(MODEL_ORDER):

        values = folds.loc[
            folds["model"].eq(model),
            metric
        ].dropna().to_numpy()

        if len(values) == 0:

            ax.text(
                i,
                0.05,
                "N/A",
                ha="center",
                fontsize=9
            )

            continue

        assert len(values) == 15

        box = ax.boxplot(
            [values],
            positions=[i],
            widths=0.5,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False
        )

        box["boxes"][0].set_facecolor(
            COLORS[model]
        )

        box["boxes"][0].set_alpha(0.45)

        jitter = rng.uniform(
            -0.12,
            0.12,
            size=len(values)
        )

        ax.scatter(
            i + jitter,
            values,
            color=COLORS[model],
            s=15,
            alpha=0.75,
            zorder=3
        )

    ax.set_xticks(
        range(len(MODEL_ORDER)),
        MODEL_ORDER
    )

    ax.set_title(
        METRICS[metric]["label"]
    )

    ax.set_ylabel(
        METRICS[metric]["label"]
    )

    ax.grid(axis="y", alpha=0.2)

    if metric in ["spearman", "pr_auc_ap"]:
        ax.set_ylim(0, 1.05)

fig.suptitle(
    "Scenario A: Outer-Fold Performance Distributions",
    fontsize=15
)

save_figure(
    fig,
    "model_fold_distributions.png"
)


# --------------------------------------------------
# 5. Paired fold win heatmap
# --------------------------------------------------

paired["comparison"] = (
    paired["model_a"]
    + " vs "
    + paired["model_b"]
)

comparison_order = [
    "RF vs M1",
    "RF vs K1",
    "RF vs K2",
    "CNN vs M1",
    "CNN vs K1",
    "CNN vs K2",
    "RF vs CNN"
]

wins = paired.pivot(
    index="comparison",
    columns="metric",
    values="model_a_wins"
).reindex(
    index=comparison_order,
    columns=list(METRICS)
)

assert wins.shape == (7, 4)
assert wins.notna().all().all()

fig, ax = plt.subplots(
    figsize=(9, 6)
)

im = ax.imshow(
    wins.to_numpy(),
    cmap="Blues",
    vmin=0,
    vmax=15,
    aspect="auto"
)

ax.set_xticks(
    range(4),
    ["MAE", "RMSE", "Spearman", "AP"]
)

ax.set_yticks(
    range(7),
    comparison_order
)

for i in range(7):

    for j in range(4):

        value = int(wins.iloc[i, j])

        ax.text(
            j,
            i,
            f"{value}/15",
            ha="center",
            va="center",
            color="white" if value >= 9 else "black",
            fontsize=11
        )

fig.colorbar(
    im,
    ax=ax,
    label="Outer folds won by first model"
)

ax.set_title(
    "Scenario A: Paired Outer-Fold Wins"
)

save_figure(
    fig,
    "paired_model_win_heatmap.png"
)


# --------------------------------------------------
# 6. Model ranking matrix
# --------------------------------------------------

rank_matrix = rankings.pivot(
    index="model",
    columns="metric",
    values="rank"
).reindex(
    index=["M1", "RF", "CNN", "K1", "K2", "K3", "K0"],
    columns=list(METRICS)
)

assert rank_matrix.shape == (7, 4)
assert rank_matrix.isna().sum().sum() == 1

fig, ax = plt.subplots(
    figsize=(8, 6)
)

cmap = plt.get_cmap("Blues_r").copy()
cmap.set_bad("#DDDDDD")

im = ax.imshow(
    np.ma.masked_invalid(
        rank_matrix.to_numpy(dtype=float)
    ),
    cmap=cmap,
    vmin=1,
    vmax=7,
    aspect="auto"
)

ax.set_xticks(
    range(4),
    ["MAE", "RMSE", "Spearman", "AP"]
)

ax.set_yticks(
    range(7),
    rank_matrix.index
)

for i in range(7):

    for j in range(4):

        value = rank_matrix.iloc[i, j]

        ax.text(
            j,
            i,
            "N/A" if pd.isna(value) else str(int(value)),
            ha="center",
            va="center",
            fontsize=11,
            color=(
                "white"
                if pd.notna(value) and value <= 3
                else "black"
            )
        )

fig.colorbar(
    im,
    ax=ax,
    label="Rank (1 = best)"
)

ax.set_title(
    "Scenario A: Model Rankings by Metric"
)

save_figure(
    fig,
    "model_metric_rankings.png"
)


# --------------------------------------------------
# 7. Final checks
# --------------------------------------------------

assert len(list(OUTPUT.glob("*.csv"))) == 5
assert len(list(OUTPUT.glob("*.png"))) == 8

print("\nCSV files:", 5)
print("PNG files:", 8)

print("\nSCENARIO A VISUALIZATION: PASS")
