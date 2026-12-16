"""Visualize paired bootstrap confidence intervals for Scenario A."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

OUTPUT = ROOT / "reports/scenario_a_model_comparison"

INPUT = OUTPUT / "paired_bootstrap_confidence_intervals.csv"

SETTINGS = {
    "mae": ("MAE", False, "mae"),
    "rmse": ("RMSE", False, "rmse"),
    "spearman": ("Spearman correlation", True, "spearman"),
    "pr_auc_ap": ("Average precision (AP)", True, "ap"),
}


def plot_metric(df, metric, title, higher_is_better, suffix):

    part = df.loc[df.metric == metric].copy()

    expected_count = 9 if metric == "pr_auc_ap" else 7

    assert len(part) == expected_count
    assert part.n_valid.eq(2000).all()

    values = part[
        ["difference", "ci_low", "ci_high"]
    ].to_numpy()

    assert np.isfinite(values).all()
    assert (part.ci_low <= part.ci_high).all()

    part = part.reset_index(drop=True)

    labels = (
        part.candidate + " - " + part.baseline
    )

    fig, ax = plt.subplots(
        figsize=(11, 0.65 * len(part) + 2.5)
    )

    for i, row in part.iterrows():

        if row.favored_model == row.candidate:
            color = "#16836C"
        elif row.favored_model == row.baseline:
            color = "#64748B"
        else:
            color = "#B8860B"

        ax.hlines(
            i,
            row.ci_low,
            row.ci_high,
            color=color,
            linewidth=2.2,
        )

        ax.vlines(
            [row.ci_low, row.ci_high],
            i - 0.09,
            i + 0.09,
            color=color,
            linewidth=1.4,
        )

        ax.scatter(
            row.difference,
            i,
            color=color,
            s=45,
            zorder=3,
        )

    ax.axvline(
        0,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
    )

    ax.set_yticks(np.arange(len(part)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        f"{title} difference (candidate - baseline)"
    )

    ax.set_title(
        f"Scenario A: Paired {title} comparisons",
        fontsize=14,
        fontweight="bold",
        pad=16,
    )

    ax.grid(
        axis="x",
        linestyle=":",
        alpha=0.3,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if higher_is_better:
        direction = (
            "Negative: baseline favored | "
            "Positive: candidate favored"
        )
    else:
        direction = (
            "Negative: candidate favored | "
            "Positive: baseline favored"
        )

    fig.text(
        0.5,
        0.055,
        direction,
        ha="center",
        fontsize=10,
    )

    fig.text(
        0.5,
        0.018,
        "95% pointwise percentile CIs | "
        "2,000 paired source-group draws | "
        "Fixed outer-test predictions",
        ha="center",
        fontsize=9,
        color="#555555",
    )

    fig.tight_layout(rect=[0, 0.10, 1, 1])

    path = OUTPUT / f"paired_bootstrap_{suffix}.png"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Saved: {path.name}")
    print(f"Comparisons: {len(part)}")


def main():

    df = pd.read_csv(INPUT)

    assert len(df) == 30

    assert not df.duplicated(
        ["candidate", "baseline", "metric"]
    ).any()

    assert df.scenario.eq("A").all()

    for metric, settings in SETTINGS.items():
        plot_metric(df, metric, *settings)

    print("\nTotal figures: 4")
    print("PAIRED BOOTSTRAP VISUALIZATION: PASS")


if __name__ == "__main__":
    main()
