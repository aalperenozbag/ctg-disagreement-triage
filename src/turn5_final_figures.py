"""Generate final Turn 5 figures from validated team results."""

import argparse
import hashlib
import json
import subprocess
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


BUDGETS = [5, 10, 15, 20, 30, 50]

STRATEGIES = [
    "S0", "S1", "S2", "S3",
    "S4", "S5", "oracle",
]

ROTATIONS = [
    "A", "B-doctor1", "B-doctor2",
    "B-doctor3", "B-reader-mean",
]

ROTATION_MAP = {
    "A": "A",
    "doctor1": "B-doctor1",
    "doctor2": "B-doctor2",
    "doctor3": "B-doctor3",
    "B-mean": "B-reader-mean",
}

KEYS = ["rotation", "budget_pct", "strategy"]

STYLES = {
    "S0": ("#777777", "--", "o"),
    "S1": ("#9467bd", "-.", "s"),
    "S2": ("#e69f00", "-.", "^"),
    "S3": ("#009e73", "-", "D"),
    "S4": ("#0072b2", "-", "o"),
    "S5": ("#d55e00", "-", "s"),
    "oracle": ("#222222", ":", "x"),
}

LABELS = {
    "S0": "S0 - Random expectation",
    "oracle": "Oracle",
}


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def prepare_plot_data(summary, points):

    recall = summary.loc[
        summary.metric == "recall_at_k"
    ].copy()

    expected = set(product(
        ROTATIONS, BUDGETS, STRATEGIES
    ))

    if len(recall) != 210:
        raise ValueError("Invalid recall row count")

    if recall.duplicated(KEYS).any():
        raise ValueError("Duplicate recall keys")

    if set(recall[KEYS].itertuples(
        index=False, name=None
    )) != expected:
        raise ValueError("Incomplete recall coverage")

    if not (
        recall.n_boot.eq(2000).all()
        and recall.n_valid.eq(2000).all()
        and recall.ci_available.eq(True).all()
    ):
        raise ValueError("Incomplete bootstrap results")

    columns = [
        "estimate", "ci_reference_estimate",
        "ci_low", "ci_high",
    ]

    values = recall[columns].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite recall results")

    if ((values < 0) | (values > 1)).any():
        raise ValueError("Recall outside [0, 1]")

    if (recall.ci_low > recall.ci_high).any():
        raise ValueError("Invalid confidence interval")

    points = points.copy()

    points["rotation"] = points.rotation.map(
        ROTATION_MAP
    )

    if len(points) != 210:
        raise ValueError("Invalid point estimate count")

    merged = recall.merge(
        points[KEYS + ["recall_at_k"]],
        on=KEYS,
        validate="one_to_one",
    )

    if len(merged) != 210:
        raise ValueError("Incomplete point alignment")

    np.testing.assert_allclose(
        merged.estimate,
        merged.recall_at_k,
        atol=1e-10,
        rtol=0,
    )

    random = merged.strategy.eq("S0")

    if not merged.loc[
        random, "ci_estimand"
    ].eq("expected_random_review").all():
        raise ValueError("Invalid S0 estimand")

    if not merged.loc[
        ~random, "ci_estimand"
    ].eq("strategy_metric").all():
        raise ValueError("Invalid strategy estimand")

    np.testing.assert_allclose(
        merged.loc[~random, "estimate"],
        merged.loc[~random, "ci_reference_estimate"],
        atol=1e-10,
        rtol=0,
    )

    merged["plot_estimate"] = np.where(
        random,
        merged.ci_reference_estimate,
        merged.estimate,
    )

    return merged


def plot_final(data, rotation, output, filename, title):

    frame = data.loc[data.rotation == rotation]

    if len(frame) != 42:
        raise ValueError("Invalid plot coverage")

    fig, ax = plt.subplots(figsize=(9.5, 6.5))

    try:
        for strategy in STRATEGIES:

            part = frame.loc[
                frame.strategy == strategy
            ].sort_values("budget_pct")

            if part.budget_pct.tolist() != BUDGETS:
                raise ValueError("Invalid budget coverage")

            x = part.budget_pct.to_numpy()
            y = part.plot_estimate.to_numpy() * 100
            low = part.ci_low.to_numpy() * 100
            high = part.ci_high.to_numpy() * 100

            color, linestyle, marker = STYLES[strategy]

            ax.fill_between(
                x, low, high,
                color=color,
                alpha=0.13,
                linewidth=0,
            )

            ax.plot(
                x, y,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=5,
                linewidth=(
                    2.5 if strategy in ["S4", "S5"]
                    else 1.7
                ),
                label=LABELS.get(strategy, strategy),
            )

        ax.set_title(
            title,
            fontsize=15,
            fontweight="bold",
            pad=14,
        )

        ax.set_xlabel("Review budget (%)", fontsize=12)
        ax.set_ylabel("Recall@k (%)", fontsize=12)

        ax.set_xticks(BUDGETS)
        ax.set_xlim(3, 52)
        ax.set_ylim(0, 103)
        ax.set_yticks(np.arange(0, 101, 20))

        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=100)
        )

        ax.grid(axis="y", alpha=0.22)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            frameon=False,
            fontsize=10,
        )

        fig.text(
            0.5, 0.035,
            "Shaded bands: pointwise 95% source-group "
            "bootstrap confidence intervals (2,000 draws).",
            ha="center",
            fontsize=8.5,
        )

        fig.text(
            0.5, 0.012,
            "S0 shows analytical random expectation "
            "to match its confidence-interval estimand.",
            ha="center",
            fontsize=8.5,
        )

        fig.subplots_adjust(
            left=0.11,
            right=0.97,
            top=0.90,
            bottom=0.29,
        )

        assert len(ax.lines) == 7
        assert len(ax.collections) == 7

        for extension in ["png", "pdf"]:

            path = output / f"{filename}.{extension}"

            fig.savefig(
                path,
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )

            assert path.stat().st_size > 1000

    finally:
        plt.close(fig)


def build_final(mine, alperen, output):

    mine = Path(mine)
    alperen = Path(alperen)
    output = Path(output)

    if output.exists():
        raise FileExistsError(output)

    run = json.loads(
        (mine / "run.json").read_text()
    )

    if not (
        run["complete"]
        and run["protocol_confirmed"]
        and run["n_boot"] == 2000
        and run["seed"] == 42
    ):
        raise ValueError("Invalid inference manifest")

    summary = pd.read_csv(mine / "budget_summary.csv")
    pairs = pd.read_csv(mine / "paired_comparisons.csv")
    relative = pd.read_csv(mine / "relative_to_random.csv")

    points = pd.read_csv(
        alperen / "point_estimates.csv"
    )

    merged = prepare_plot_data(summary, points)

    plot_data = merged.loc[
        merged.rotation.isin(["A", "B-reader-mean"])
    ].copy()

    reader_data = merged.loc[
        merged.rotation.isin(ROTATIONS[1:4])
    ].copy()

    relative_10 = relative.loc[
        relative.budget_pct.eq(10)
        & relative.strategy.isin(["S4", "S5"])
    ].copy()

    primary = pairs.loc[pairs.primary].copy()

    assert len(plot_data) == 84
    assert len(reader_data) == 126
    assert len(relative_10) == 10
    assert len(primary) == 48

    sources = [
        mine / "budget_summary.csv",
        mine / "paired_comparisons.csv",
        mine / "relative_to_random.csv",
        mine / "bootstrap_draws.npz",
        mine / "run.json",
        alperen / "point_estimates.csv",
    ]

    source_hashes = {
        str(path): sha256(path)
        for path in sources
    }

    output.mkdir(parents=True, exist_ok=False)

    plot_final(
        merged, "A", output,
        "figure3_scenario_a",
        "Figure 3. Scenario A - Budget vs. Recall",
    )

    plot_final(
        merged, "B-reader-mean", output,
        "scenario_b_budget_recall",
        "Scenario B - Budget vs. Recall (Reader Mean)",
    )

    plot_data.to_csv(
        output / "plot_data.csv", index=False
    )

    reader_data.to_csv(
        output / "reader_level_results.csv", index=False
    )

    relative_10.to_csv(
        output / "relative_improvement_10pct.csv",
        index=False,
    )

    primary.to_csv(
        output / "primary_holm_comparisons.csv",
        index=False,
    )

    manifest = {
        "status": "final_figures_pending_visual_review",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "confidence_intervals_included": True,
        "holm_comparisons_included": True,
        "confidence_level": 0.95,
        "bootstrap_repetitions": 2000,
        "bootstrap_seed": 42,
        "budgets": BUDGETS,
        "strategies": STRATEGIES,
        "plot_rows": len(plot_data),
        "reader_level_rows": len(reader_data),
        "model_retraining": False,
        "bootstrap_recomputed": False,
        "s0_plot_estimand": "analytical_random_expectation",
        "s0_original_estimate_preserved": True,
        "source_hashes": source_hashes,
        "generator_sha256": sha256(__file__),
    }

    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    records = [
        {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(output.iterdir())
        if path.is_file()
    ]

    pd.DataFrame(records).to_csv(
        output / "artifact_checksums.csv",
        index=False,
    )

    print("FINAL FIGURE GENERATION: COMPLETE")
    print("Output:", output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mine",
        type=Path,
        default=Path(
            "results/2026-12-17/mine-budget-analysis"
        ),
    )

    parser.add_argument(
        "--alperen",
        type=Path,
        default=Path(
            "results/2026-12-17/alperen-turn5"
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    build_final(
        args.mine,
        args.alperen,
        args.output,
    )


if __name__ == "__main__":
    main()
