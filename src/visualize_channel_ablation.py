"""Turn 6 channel ablation tables and visualizations."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "reports/channel_ablation_analysis"
OUTPUT = SOURCE / "figures"
TABLES = SOURCE / "tables"

METRICS = {
    "mae": "MAE",
    "rmse": "RMSE",
    "spearman": "Spearman correlation",
    "pr_auc_ap": "Average precision",
}

SCENARIOS = {
    "a": "Scenario A",
    "b-doctor1": "B - Doctor 1",
    "b-doctor2": "B - Doctor 2",
    "b-doctor3": "B - Doctor 3",
}

CONDITIONS = {
    "fhr_only": "FHR only",
    "fhr_ua": "FHR + UA",
    "full": "Full",
}

COLORS = {
    "fhr_only": "#64748b",
    "fhr_ua": "#2563eb",
    "full": "#0d9488",
}

PAIRS = {
    ("fhr_only", "fhr_ua"): "UA",
    ("fhr_ua", "full"): "AFM availability",
    ("fhr_only", "full"): "UA + AFM",
}


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, filename):

    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path.name, flush=True)


def validate():

    manifest = json.loads(
        (SOURCE / "bootstrap_manifest.json").read_text()
    )

    assert manifest["status"] == "completed"
    assert manifest["pilot"] is False
    assert manifest["n_bootstrap_draws"] == 2000

    for name, expected in manifest["output_sha256"].items():
        assert sha256(SOURCE / name) == expected

    for section in ("input_sha256", "implementation_sha256"):
        for name, expected in manifest[section].items():
            assert sha256(ROOT / name) == expected

    df = pd.read_csv(
        SOURCE / "paired_bootstrap_confidence_intervals.csv"
    )

    assert len(df) == 96
    assert df.ci_available.all()
    assert df.n_valid.eq(2000).all()
    assert df.n_groups.eq(1357).all()
    assert df.n_outer_folds.eq(15).all()
    assert df.excludes_zero.sum() == 66

    keys = [
        "model",
        "scenario",
        "baseline_condition",
        "candidate_condition",
        "metric",
    ]

    assert not df.duplicated(keys).any()

    np.testing.assert_allclose(
        df.candidate_mean - df.baseline_mean,
        df.difference,
        atol=1e-10,
        rtol=1e-10,
    )

    assert (
        df.difference_ci_low <= df.difference_ci_high
    ).all()

    draws = pd.read_csv(
        SOURCE / "paired_bootstrap_draws.csv.gz"
    )

    assert len(draws) == 192000

    assert not draws.duplicated(
        keys + ["draw_id"]
    ).any()

    np.testing.assert_allclose(
        draws.candidate_value - draws.baseline_value,
        draws.difference,
        atol=1e-10,
        rtol=1e-10,
    )

    for key, group in draws.groupby(keys):

        assert len(group) == 2000
        assert set(group.draw_id) == set(range(1, 2001))

        mask = np.ones(len(df), dtype=bool)

        for col, value in zip(keys, key):
            mask &= df[col].eq(value).to_numpy()

        row = df.loc[mask].iloc[0]

        np.testing.assert_allclose(
            np.quantile(group.difference, [0.025, 0.975]),
            [row.difference_ci_low, row.difference_ci_high],
            atol=1e-10,
            rtol=1e-10,
        )

    print("BOOTSTRAP FILE INTEGRITY: PASS")
    print("ALL 96 CONFIDENCE INTERVALS: VERIFIED")

    return df


def build_performance(df):

    frames = []

    for role in ("baseline", "candidate"):

        frame = df[[
            "model",
            "scenario",
            "metric",
            f"{role}_condition",
            f"{role}_mean",
            f"{role}_ci_low",
            f"{role}_ci_high",
        ]].copy()

        frame.columns = [
            "model",
            "scenario",
            "metric",
            "condition",
            "mean",
            "ci_low",
            "ci_high",
        ]

        frames.append(frame)

    raw = pd.concat(frames, ignore_index=True)

    keys = [
        "model", "scenario", "metric", "condition"
    ]

    for _, group in raw.groupby(keys):

        for col in ("mean", "ci_low", "ci_high"):

            np.testing.assert_allclose(
                group[col],
                group[col].iloc[0],
                atol=1e-10,
                rtol=1e-10,
            )

    performance = raw.drop_duplicates(keys)

    assert len(performance) == 96

    return performance


def export_tables(df, performance):

    performance.to_csv(
        TABLES / "channel_performance_long.csv",
        index=False,
    )

    wide = performance.pivot(
        index=["model", "scenario", "condition"],
        columns="metric",
        values="mean",
    ).reset_index()

    assert len(wide) == 24

    wide.to_csv(
        TABLES / "channel_performance_summary.csv",
        index=False,
    )

    df[df.scenario.eq("a")].to_csv(
        TABLES / "scenario_a_bootstrap_results.csv",
        index=False,
    )

    df[~df.scenario.eq("a")].to_csv(
        TABLES / "scenario_b_bootstrap_results.csv",
        index=False,
    )

    print("RESULT TABLES: 4/4 SAVED")


def plot_performance(performance, metric):

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 5),
        sharey=True,
    )

    x = np.arange(len(SCENARIOS))
    width = 0.24

    for ax, model in zip(axes, ("RF", "CNN")):

        for j, condition in enumerate(CONDITIONS):

            sub = performance[
                performance.model.eq(model)
                & performance.metric.eq(metric)
                & performance.condition.eq(condition)
            ].set_index("scenario").loc[list(SCENARIOS)]

            means = sub["mean"].to_numpy()

            positions = x + (j - 1) * width

            ax.bar(
                positions,
                means,
                width,
                label=CONDITIONS[condition],
                color=COLORS[condition],
            )

            ax.vlines(
                positions,
                sub.ci_low,
                sub.ci_high,
                color="#222222",
                linewidth=1,
            )

            ax.set_xticks(x)
            ax.set_xticklabels(
                SCENARIOS.values(),
                rotation=20,
                ha="right",
            )

        ax.set_title(model)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0].set_ylabel(METRICS[metric])

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
    )

    fig.suptitle(
        f"Channel ablation: {METRICS[metric]}",
        fontweight="bold",
    )

    fig.text(
        0.5, 0.01,
        "Equal-weight outer-fold means; "
        "nominal 95% source-group bootstrap intervals.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.83])

    save(fig, f"channel_performance_{metric}.png")


def forest(ax, rows, metric):

    labels = []

    for i, row in enumerate(rows.itertuples()):

        pair = (
            row.baseline_condition,
            row.candidate_condition,
        )

        labels.append(
            f"{row.model} | "
            f"{SCENARIOS[row.scenario]} | "
            f"{PAIRS[pair]}"
        )

        better = (
            row.difference < 0
            if metric in ("mae", "rmse")
            else row.difference > 0
        )

        color = (
            "#64748b" if not row.excludes_zero
            else "#15803d" if better
            else "#b91c1c"
        )

        ax.hlines(
            i,
            row.difference_ci_low,
            row.difference_ci_high,
            color=color,
            linewidth=2,
        )

        ax.scatter(
            row.difference,
            i,
            color=color,
            s=35,
            zorder=3,
        )

    ax.axvline(
        0,
        color="#333333",
        linestyle="--",
        linewidth=1,
    )

    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)

    direction = (
        "Negative favors candidate"
        if metric in ("mae", "rmse")
        else "Positive favors candidate"
    )

    ax.set_xlabel(
        f"Candidate minus baseline ({direction})"
    )


def plot_forest(df, metric, scenario_a):

    sub = df[df.metric.eq(metric)]

    sub = sub[
        sub.scenario.eq("a")
        if scenario_a
        else ~sub.scenario.eq("a")
    ]

    label = "A" if scenario_a else "B"

    fig, ax = plt.subplots(
        figsize=(10, max(4, len(sub) * 0.40 + 1.8))
    )

    forest(ax, sub, metric)

    ax.set_title(
        f"Scenario {label}: {METRICS[metric]}\n"
        "Paired source-group bootstrap, 95% CI",
        fontweight="bold",
    )

    fig.text(
        0.5, 0.01,
        "Green: candidate favored; red: baseline favored; "
        "gray: interval includes zero.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])

    save(
        fig,
        f"scenario_{label.lower()}_forest_{metric}.png",
    )


def plot_contribution(df, baseline, candidate, name):

    sub = df[
        df.metric.eq("mae")
        & df.baseline_condition.eq(baseline)
        & df.candidate_condition.eq(candidate)
    ]

    assert len(sub) == 8

    fig, ax = plt.subplots(figsize=(10, 5.5))

    forest(ax, sub, "mae")

    ax.set_title(
        f"{name} contribution to MAE\n"
        "Paired source-group bootstrap, 95% CI",
        fontweight="bold",
    )

    fig.tight_layout()

    save(
        fig,
        f"{name.lower().replace(' ', '_')}_contribution_mae.png",
    )


def plot_model_comparison(performance):

    sub = performance[
        performance.metric.eq("mae")
    ]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(11, 8),
        sharey=True,
    )

    x = np.arange(3)

    for ax, scenario in zip(
        axes.flat, SCENARIOS
    ):

        for model, offset, color in (
            ("RF", -0.18, "#2563eb"),
            ("CNN", 0.18, "#d97706"),
        ):

            data = sub[
                sub.model.eq(model)
                & sub.scenario.eq(scenario)
            ].set_index("condition").loc[list(CONDITIONS)]

            ax.bar(
                x + offset,
                data["mean"],
                0.34,
                label=model,
                color=color,
            )

            ax.vlines(
                x + offset,
                data.ci_low,
                data.ci_high,
                color="#222222",
                linewidth=1,
            )

        ax.set_title(SCENARIOS[scenario])
        ax.set_xticks(x)
        ax.set_xticklabels(CONDITIONS.values())
        ax.set_ylabel("MAE")
        ax.grid(axis="y", alpha=0.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=False,
    )

    fig.suptitle(
        "RF versus CNN across channel conditions",
        fontweight="bold",
    )

    fig.text(
        0.5, 0.01,
        "Descriptive model comparison; intervals are "
        "not paired RF-CNN difference intervals.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.88])

    save(fig, "rf_cnn_channel_comparison_mae.png")


def main():

    df = validate()

    performance = build_performance(df)

    if OUTPUT.exists() or TABLES.exists():
        raise FileExistsError(
            "Figures or tables already exist."
        )

    OUTPUT.mkdir()
    TABLES.mkdir()

    export_tables(df, performance)

    for metric in METRICS:

        plot_performance(performance, metric)
        plot_forest(df, metric, True)
        plot_forest(df, metric, False)

    plot_contribution(
        df,
        "fhr_only",
        "fhr_ua",
        "UA",
    )

    plot_contribution(
        df,
        "fhr_ua",
        "full",
        "AFM availability",
    )

    plot_model_comparison(performance)

    figures = sorted(OUTPUT.glob("*.png"))
    tables = sorted(TABLES.glob("*.csv"))

    assert len(figures) == 15
    assert len(tables) == 4

    manifest = {
        "source_manifest_sha256": sha256(
            SOURCE / "bootstrap_manifest.json"
        ),
        "script_sha256": sha256(
            Path(__file__).resolve()
        ),
        "dpi": 300,
        "figures": len(figures),
        "tables": len(tables),
        "output_sha256": {
            str(p.relative_to(SOURCE)): sha256(p)
            for p in figures + tables
        },
    }

    (SOURCE / "visualization_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    print("\n===== FINAL VISUALIZATION SUMMARY =====")
    print("Figures:", len(figures))
    print("Tables:", len(tables))
    print("Verified confidence intervals: 96")
    print("Verified bootstrap rows: 192000")
    print("Model retraining: NO")
    print("CHANNEL ABLATION VISUALIZATION: COMPLETE")


if __name__ == "__main__":
    main()
