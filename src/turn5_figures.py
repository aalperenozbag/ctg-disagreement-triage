"""Turn 5 budget-recall figures from validated point estimates."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BUDGETS = (5, 10, 15, 20, 30, 50)

STRATEGIES = (
    "S0", "S1", "S2", "S3",
    "S4", "S5", "oracle"
)

ROTATIONS = (
    "A", "B-mean",
    "doctor1", "doctor2", "doctor3"
)

KEYS = [
    "rotation", "budget_pct", "strategy"
]

STYLES = {
    "S0": ("Random selection", "#777777", "--", "o"),
    "S1": ("Median proximity", "#9467bd", ":", "v"),
    "S2": ("Ensemble variance", "#e69f00", "-.", "^"),
    "S3": ("Signal missingness", "#56b4e9", "-", "s"),
    "S4": ("Direct prediction", "#0072b2", "-", "o"),
    "S5": ("Rater-based prediction", "#009e73", "-", "D"),
    "oracle": ("Oracle (reference)", "#222222", "--", "x"),
}


def validate_points(frame):

    required = set(KEYS + [
        "recall_at_k",
        "precision_at_k",
        "mean_selected_disagreement",
    ])

    if not required <= set(frame.columns):
        raise ValueError("Missing required columns")

    if frame.columns.duplicated().any():
        raise ValueError("Duplicate columns")

    expected = pd.MultiIndex.from_product(
        [ROTATIONS, BUDGETS, STRATEGIES],
        names=KEYS
    )

    actual = pd.MultiIndex.from_frame(frame[KEYS])

    if (
        not actual.is_unique
        or len(actual) != len(expected)
        or len(expected.difference(actual))
    ):
        raise ValueError("Incomplete or duplicate point estimates")

    for column in ["recall_at_k", "precision_at_k"]:
        values = frame[column].to_numpy(float)

        if not np.isfinite(values).all():
            raise ValueError(f"Undefined {column}")

        if ((values < 0) | (values > 1)).any():
            raise ValueError(f"Invalid {column}")

    truth = frame[
        "mean_selected_disagreement"
    ].to_numpy(float)

    if not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError("Invalid disagreement values")

    return frame.sort_values(KEYS).reset_index(drop=True)


def validate_intervals(points, intervals):

    required = set(KEYS + [
        "recall_ci_low",
        "recall_ci_high"
    ])

    if not required <= set(intervals.columns):
        raise ValueError("Missing confidence interval columns")

    if intervals.columns.duplicated().any():
        raise ValueError("Duplicate CI columns")

    expected = pd.MultiIndex.from_frame(points[KEYS])
    actual = pd.MultiIndex.from_frame(intervals[KEYS])

    if (
        not actual.is_unique
        or len(actual) != len(expected)
        or len(expected.difference(actual))
    ):
        raise ValueError("CI keys do not match point estimates")

    merged = points.merge(
        intervals[KEYS + [
            "recall_ci_low",
            "recall_ci_high"
        ]],
        on=KEYS,
        validate="one_to_one"
    )

    low = merged.recall_ci_low.to_numpy(float)
    high = merged.recall_ci_high.to_numpy(float)

    if not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError("Undefined confidence intervals")

    if ((low < 0) | (high > 1) | (low > high)).any():
        raise ValueError("Invalid confidence interval bounds")

    return merged


def relative_improvement(points):

    baseline = points[
        points.strategy == "S0"
    ].set_index(
        ["rotation", "budget_pct"]
    ).recall_at_k

    selected = points[
        (points.budget_pct == 10)
        & points.strategy.isin(["S4", "S5"])
    ][KEYS + ["recall_at_k"]].copy()

    selected = selected.join(
        baseline.rename("random_recall"),
        on=["rotation", "budget_pct"]
    )

    selected["recall_gain_pp"] = 100 * (
        selected.recall_at_k
        - selected.random_recall
    )

    selected["recall_ratio"] = (
        selected.recall_at_k
        / selected.random_recall.replace(0, np.nan)
    )

    selected["relative_improvement_pct"] = (
        selected.recall_ratio - 1
    ) * 100

    return selected


def plot_budget_curve(
    points,
    rotation,
    destination,
    with_ci=False
):

    part = points[points.rotation == rotation]

    fig, ax = plt.subplots(
        figsize=(9.5, 6.5),
        layout="constrained"
    )

    for strategy in STRATEGIES:

        label, color, linestyle, marker = STYLES[strategy]

        data = part[
            part.strategy == strategy
        ].sort_values("budget_pct")

        x = data.budget_pct.to_numpy(float)
        y = 100 * data.recall_at_k.to_numpy(float)

        display = (
            label if strategy == "oracle"
            else f"{strategy}: {label}"
        )

        ax.plot(
            x, y,
            label=display,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=5,
            linewidth=2.4 if strategy in ("S4", "S5") else 1.7,
        )

        if with_ci:
            ax.fill_between(
                x,
                100 * data.recall_ci_low.to_numpy(float),
                100 * data.recall_ci_high.to_numpy(float),
                color=color,
                alpha=0.10,
                linewidth=0
            )

    if rotation == "A":
        title = "Figure 3 | Scenario A"
    else:
        title = "Supplementary | Scenario B (reader mean)"

    subtitle = (
        "Point estimates and 95% confidence intervals"
        if with_ci
        else "Preliminary point estimates - confidence intervals pending"
    )

    ax.set_title(
        title + "\n" + subtitle,
        fontsize=13,
        pad=14
    )

    ax.set_xlabel("Review budget (%)", fontsize=11)

    ax.set_ylabel(
        "High-disagreement segments captured (%)",
        fontsize=11
    )

    ax.set_xticks(BUDGETS)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_xlim(3, 52)
    ax.set_ylim(0, 103)

    ax.grid(axis="y", alpha=0.20)

    ax.spines[["top", "right"]].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        frameon=False,
        fontsize=9
    )

    for extension in ["png", "pdf"]:
        fig.savefig(
            destination.with_suffix("." + extension),
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_preview(points_path, output):

    points = validate_points(pd.read_csv(points_path))

    output.mkdir(parents=True, exist_ok=False)

    plot_budget_curve(
        points,
        "A",
        output / "figure3_scenario_a"
    )

    plot_budget_curve(
        points,
        "B-mean",
        output / "scenario_b_budget_recall"
    )

    points[
        points.rotation.isin(["A", "B-mean"])
    ].to_csv(
        output / "plot_data.csv",
        index=False
    )

    points[
        points.rotation.isin(
            ["doctor1", "doctor2", "doctor3"]
        )
    ].to_csv(
        output / "reader_level_results.csv",
        index=False
    )

    relative_improvement(points).to_csv(
        output / "relative_improvement_10pct.csv",
        index=False
    )

    manifest = {
        "status": "preliminary_pending_team_inference",
        "input_sha256": sha256(points_path),
        "budgets": list(BUDGETS),
        "strategies": list(STRATEGIES),
        "point_estimate_rows": len(points),
        "confidence_intervals_included": False,
        "holm_comparisons_included": False,
        "model_retraining": False,
        "aggregation": (
            "Equal outer-fold means; B averages "
            "three readers within each matched fold."
        )
    }

    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    files = sorted(
        p for p in output.iterdir()
        if p.is_file()
    )

    pd.DataFrame([
        {
            "file": p.name,
            "bytes": p.stat().st_size,
            "sha256": sha256(p)
        }
        for p in files
    ]).to_csv(
        output / "artifact_checksums.csv",
        index=False
    )

    print("Validated point estimates:", len(points))
    print("Scenario A figure: CREATED")
    print("Scenario B figure: CREATED")
    print("Reader-level results: SAVED")
    print("10% relative improvement: SAVED")
    print("Confidence intervals: PENDING")
    print("Output:", output)
    print("FIGURE PREVIEW GENERATION: PASS")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--points",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    build_preview(args.points, args.output)
