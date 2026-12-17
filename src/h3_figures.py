"""Generate H3 publication figures from validated bootstrap results."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["RF", "CNN", "XGBoost", "Ridge", "Ridge_Raters"]

READERS = ["", "doctor1", "doctor2", "doctor3"]

ROTATIONS = ["Scenario A", "Doctor 1", "Doctor 2", "Doctor 3"]

GROUPS = ["Low", "Medium", "High"]

STATISTICS = [f"{group}_mean" for group in GROUPS]

COLORS = {
    "RF": "#0072B2",
    "CNN": "#D55E00",
    "XGBoost": "#009E73",
    "Ridge": "#CC79A7",
    "Ridge_Raters": "#E69F00",
}

DESCRIPTIVE = "full_dataset_descriptive"

FOOTNOTE = (
    "Pointwise 95% source-group bootstrap CIs; "
    "2,000 repetitions, seed 42. Exploratory analysis."
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_table(path):
    return pd.read_csv(
        path,
        keep_default_na=False,
        low_memory=False,
    )


def load_inputs(root):
    manifest = json.loads(
        (root / "run.json").read_text()
    )

    names = [
        "bootstrap_summary.csv",
        "high_low_contrasts.csv",
        "train_only_sensitivity.csv",
    ]

    for name in names:
        assert sha256(root / name) == (
            manifest["source_hashes"][name]
        ), name

    summary, contrasts, sensitivity = [
        read_table(root / name)
        for name in names
    ]

    assert len(summary) == 264
    assert len(contrasts) == 44
    assert len(sensitivity) == 20

    keys = [
        "scenario", "reader", "model", "target",
        "outcome_type", "threshold_scope", "statistic",
    ]

    assert not summary.duplicated(keys).any()
    assert not contrasts.duplicated(keys).any()

    assert not sensitivity.duplicated(
        ["scenario", "reader", "model"]
    ).any()

    for frame in [summary, contrasts]:

        values = frame[
            ["point_estimate", "ci_lower", "ci_upper"]
        ].to_numpy(dtype=float)

        assert np.isfinite(values).all()

        assert frame.ci_lower.le(
            frame.ci_upper
        ).all()

        assert frame.n_bootstrap.eq(2000).all()
        assert frame.n_valid.eq(2000).all()
        assert frame.confidence.eq(0.95).all()
        assert frame.status.eq("ok").all()

    disagreement = summary.loc[
        summary.outcome_type.eq("true_disagreement")
    ].copy()

    errors = summary.loc[
        summary.outcome_type.eq("prediction_error")
        & summary.threshold_scope.eq(DESCRIPTIVE)
    ].copy()

    assert len(disagreement) == 24
    assert len(errors) == 120

    return disagreement, errors, contrasts, sensitivity


def group_points(frame):
    selected = frame.loc[
        frame.statistic.isin(STATISTICS)
    ]

    assert len(selected) == 3
    assert not selected.statistic.duplicated().any()

    selected = (
        selected.set_index("statistic")
        .loc[STATISTICS]
    )

    return (
        selected.point_estimate.to_numpy(dtype=float),
        selected.ci_lower.to_numpy(dtype=float),
        selected.ci_upper.to_numpy(dtype=float),
    )


def plot_intervals(
    ax, x, estimate, lower, upper,
    color, label=None, marker="o",
):
    x = np.asarray(x)

    assert np.isfinite(estimate).all()
    assert np.isfinite(lower).all()
    assert np.isfinite(upper).all()

    ax.vlines(
        x, lower, upper,
        color=color, linewidth=1.5,
    )

    ax.plot(
        x, estimate,
        marker=marker,
        color=color,
        linewidth=1.7,
        markersize=5,
        label=label,
    )


def format_axis(ax, ylabel):
    ax.set_xticks(range(3), GROUPS)
    ax.set_xlabel("FHR missingness group")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig, output, name, footnote=FOOTNOTE):
    fig.text(
        0.5, 0.015, footnote,
        ha="center", fontsize=8,
    )

    for extension in ["png", "pdf"]:
        path = output / f"{name}.{extension}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        assert path.stat().st_size > 1000

        print("SAVED:", path.name)

    plt.close(fig)


def figure_a(disagreement, output):
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 8)
    )

    for ax, reader, title in zip(
        axes.flat, READERS, ROTATIONS
    ):
        frame = disagreement.loc[
            disagreement.reader.eq(reader)
        ]

        estimate, lower, upper = group_points(frame)

        plot_intervals(
            ax, range(3), estimate, lower, upper,
            "#0072B2",
        )

        ax.set_title(title)
        format_axis(ax, "Mean expert disagreement")

    fig.suptitle(
        "Expert disagreement by FHR missingness",
        fontsize=15,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 0.95))

    save_figure(
        fig, output,
        "h3_figure_a_disagreement",
        footnote=FOOTNOTE + " Panel-specific Y-axis scales.",
    )


def plot_model_panel(ax, frame):
    count = 0

    for i, model in enumerate(MODELS):
        selected = frame.loc[
            frame.model.eq(model)
        ]

        estimate, lower, upper = group_points(
            selected
        )

        x = np.arange(3) + (i - 2) * 0.045

        plot_intervals(
            ax, x, estimate, lower, upper,
            COLORS[model], label=model,
        )

        count += len(estimate)

    format_axis(ax, "Mean segment MAE")

    assert count == 15

    return count


def figure_b(errors, output):
    frame = errors.loc[
        errors.scenario.eq("A")
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    assert plot_model_panel(ax, frame) == 15

    ax.set_title("Scenario A: prediction error")
    ax.legend(frameon=False, ncol=2)
    ax.set_ylim(bottom=0)

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    save_figure(
        fig, output,
        "h3_figure_b_scenario_a_errors",
    )


def figure_c(errors, output):
    frame = errors.loc[
        errors.scenario.eq("B")
    ]

    means = frame.loc[
        frame.statistic.isin(STATISTICS)
    ]

    assert len(means) == 45

    maximum = float(means.ci_upper.max())

    # Preserve the corrected shared axis.
    upper_limit = max(
        4.0, np.ceil(maximum * 2) / 2
    )

    assert maximum <= upper_limit
    assert means.ci_lower.ge(0).all()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 6),
        sharey=True,
    )

    count = 0

    for ax, reader, title in zip(
        axes, READERS[1:], ROTATIONS[1:]
    ):
        selected = frame.loc[
            frame.reader.eq(reader)
        ]

        count += plot_model_panel(ax, selected)

        ax.set_title(title)
        ax.set_ylim(0, upper_limit)

    assert count == 45

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=5,
        frameon=False,
    )

    fig.suptitle(
        "Scenario B: prediction error by reader rotation",
        fontsize=15,
    )

    fig.tight_layout(rect=(0, 0.06, 1, 0.82))

    print("FIGURE C POINTS:", count)
    print("FIGURE C MAXIMUM CI:", maximum)
    print("FIGURE C Y LIMIT:", upper_limit)

    save_figure(
        fig, output,
        "h3_figure_c_scenario_b_errors",
    )


def figure_d(contrasts, output):
    frame = contrasts.loc[
        contrasts.outcome_type.eq("prediction_error")
        & contrasts.threshold_scope.eq(DESCRIPTIVE)
    ]

    assert len(frame) == 20

    fig, axes = plt.subplots(
        2, 2, figsize=(12, 8),
        sharex=True,
    )

    for ax, reader, title in zip(
        axes.flat, READERS, ROTATIONS
    ):
        selected = (
            frame.loc[frame.reader.eq(reader)]
            .set_index("model")
            .loc[MODELS]
        )

        for i, model in enumerate(MODELS):
            row = selected.loc[model]

            ax.hlines(
                i, row.ci_lower, row.ci_upper,
                color=COLORS[model],
                linewidth=2,
            )

            ax.scatter(
                row.point_estimate, i,
                color=COLORS[model],
                s=25,
            )

        ax.axvline(
            0, color="black",
            linestyle="--", linewidth=1,
        )

        ax.set_yticks(range(5), MODELS)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("High minus Low segment MAE")
        ax.grid(axis="x", alpha=0.2)

    fig.suptitle(
        "High–Low prediction error contrasts",
        fontsize=15,
    )

    fig.tight_layout(rect=(0, 0.05, 1, 0.95))

    save_figure(
        fig, output,
        "h3_figure_d_error_contrasts",
    )


def figure_e(sensitivity, output):
    assert len(sensitivity) == 20

    x = sensitivity[
        "descriptive_high_minus_low"
    ].to_numpy(dtype=float)

    y = sensitivity[
        "train_only_high_minus_low"
    ].to_numpy(dtype=float)

    assert np.isfinite(x).all()
    assert np.isfinite(y).all()

    assert np.array_equal(
        np.sign(x), np.sign(y)
    )

    fig, ax = plt.subplots(figsize=(7, 7))

    for model in MODELS:
        selected = sensitivity.loc[
            sensitivity.model.eq(model)
        ]

        assert len(selected) == 4

        ax.scatter(
            selected.descriptive_high_minus_low,
            selected.train_only_high_minus_low,
            label=model,
            color=COLORS[model],
            s=45,
        )

    lower = min(x.min(), y.min(), 0)
    upper = max(x.max(), y.max(), 0)

    padding = max((upper - lower) * 0.08, 0.02)

    limits = [
        lower - padding,
        upper + padding,
    ]

    ax.plot(
        limits, limits,
        color="black",
        linestyle="--",
        linewidth=1,
        label="Identity line",
    )

    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Descriptive High–Low MAE")
    ax.set_ylabel("Train-only High–Low MAE")

    ax.set_title(
        "Sensitivity to missingness threshold scope"
    )

    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    fig.tight_layout(rect=(0, 0.06, 1, 1))

    save_figure(
        fig, output,
        "h3_figure_e_sensitivity",
        footnote=("Point estimates only; confidence intervals are reported in the sensitivity table. Exploratory analysis."),
    )


def build_figures(root, output):
    assert not output.exists()

    disagreement, errors, contrasts, sensitivity = (
        load_inputs(root)
    )

    output.mkdir(parents=True, exist_ok=False)

    tables = {
        "h3_disagreement_intervals.csv": disagreement,
        "h3_model_error_intervals.csv": errors,
        "h3_high_low_contrasts.csv": contrasts,
        "h3_sensitivity_comparison.csv": sensitivity,
    }

    for name, frame in tables.items():
        frame.to_csv(output / name, index=False)

        expected = read_table(root / name)
        actual = read_table(output / name)

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=False,
            check_exact=False,
            atol=1e-10,
            rtol=0,
        )

        print(name, len(frame), "TABLE PASS")

    figure_a(disagreement, output)
    figure_b(errors, output)
    figure_c(errors, output)
    figure_d(contrasts, output)
    figure_e(sensitivity, output)

    assert len(list(output.glob("*.png"))) == 5
    assert len(list(output.glob("*.pdf"))) == 5
    assert len(list(output.glob("*.csv"))) == 4

    manifest = {
        "analysis": "H3",
        "status": "generated_pending_visual_review",
        "bootstrap_repetitions": 2000,
        "bootstrap_seed": 42,
        "confidence_level": 0.95,
        "confidence_interval_type": "pointwise",
        "analysis_scope": "exploratory",
        "model_retraining": False,
        "bootstrap_recomputation": False,
        "source_hashes": {
            name: sha256(root / name)
            for name in [
                "bootstrap_summary.csv",
                "high_low_contrasts.csv",
                "train_only_sensitivity.csv",
            ]
        },
        "generator_sha256": sha256(Path(__file__)),
    }

    (output / "run.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )

    checksums = [
        {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(output.iterdir())
        if path.is_file()
    ]

    assert len(checksums) == 15

    pd.DataFrame(checksums).to_csv(
        output / "artifact_checksums.csv",
        index=False,
    )

    print("PUBLICATION TABLES: 4/4 PASS")
    print("PNG FIGURES: 5/5")
    print("PDF FIGURES: 5/5")
    print("VISUAL REVIEW: PENDING")
    print("H3 FIGURE GENERATION: PASS")


def main():
    parser = argparse.ArgumentParser(
        description="Generate H3 publication figures."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("reports/h3_analysis"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists.")

    build_figures(args.input, args.output)


if __name__ == "__main__":
    main()
