"""Stage 2: paired CTG expert-score analysis and reproducible outputs."""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, pearsonr, spearmanr, wilcoxon
from statsmodels.stats.multitest import multipletests

from eda_scores import load_scores, SCORE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "figures" / "stage-2"
RESULTS_DIR = PROJECT_ROOT / "results" / "stage-2"
ALPHA = 0.05


def check_score_ordering(df):
    """Count segments satisfying the strict expert score ordering."""
    d2_below_d1 = df["doctor2"] < df["doctor1"]
    d1_below_d3 = df["doctor1"] < df["doctor3"]
    consistent = d2_below_d1 & d1_below_d3
    results = pd.DataFrame([{
        "total_segments": len(df),
        "doctor2_below_doctor1": int(d2_below_d1.sum()),
        "doctor1_below_doctor3": int(d1_below_d3.sum()),
        "consistent_order_count": int(consistent.sum()),
        "different_order_count": int((~consistent).sum()),
        "consistent_order_percent": consistent.mean() * 100,
    }])
    print("\n--- EXPERT SCORE ORDERING ---")
    print(results.to_string(index=False))
    return results


def run_friedman_test(df, analysis_level):
    """Compare paired expert ranks and calculate Kendall's W."""
    statistic, p_value = friedmanchisquare(*(df[c] for c in SCORE_COLUMNS))
    n, k = len(df), len(SCORE_COLUMNS)
    results = pd.DataFrame([{
        "analysis_level": analysis_level,
        "n": n,
        "statistic": statistic,
        "degrees_of_freedom": k - 1,
        "p_value": p_value,
        "p_underflow": p_value == 0,
        "kendall_w": statistic / (n * (k - 1)),
        "reject_h0": p_value < ALPHA,
    }])
    print(f"\n--- FRIEDMAN TEST: {analysis_level} ---")
    print(results.to_string(index=False))
    return results


def run_pairwise_wilcoxon(df, analysis_level):
    """Perform paired signed-rank tests with within-level Holm correction."""
    results = []
    for doctor_a, doctor_b in combinations(SCORE_COLUMNS, 2):
        differences = df[doctor_a] - df[doctor_b]
        statistic, p_value = wilcoxon(
            differences.round(10), alternative="two-sided", zero_method="wilcox"
        )
        results.append({
            "analysis_level": analysis_level,
            "doctor_a": doctor_a, "doctor_b": doctor_b, "n": len(df),
            "mean_difference": differences.mean(),
            "median_difference": differences.median(),
            "statistic": statistic, "p_value": p_value,
            "p_underflow": p_value == 0,
        })
    results_df = pd.DataFrame(results)
    reject, adjusted_p, _, _ = multipletests(
        results_df["p_value"], alpha=ALPHA, method="holm"
    )
    results_df["p_holm"] = adjusted_p
    results_df["p_holm_underflow"] = adjusted_p == 0
    results_df["reject_h0"] = reject
    print(f"\n--- WILCOXON + HOLM: {analysis_level} ---")
    print(results_df.to_string(index=False))
    return results_df


def calculate_correlations(df, analysis_level):
    """Calculate linear and rank correlations for each expert pair."""
    results = []
    for doctor_a, doctor_b in combinations(SCORE_COLUMNS, 2):
        pearson_r, pearson_p = pearsonr(df[doctor_a], df[doctor_b])
        spearman_r, spearman_p = spearmanr(df[doctor_a], df[doctor_b])
        results.append({
            "analysis_level": analysis_level,
            "doctor_a": doctor_a, "doctor_b": doctor_b, "n": len(df),
            "pearson_r": pearson_r, "pearson_p": pearson_p,
            "pearson_p_underflow": pearson_p == 0,
            "spearman_r": spearman_r, "spearman_p": spearman_p,
            "spearman_p_underflow": spearman_p == 0,
        })
    results_df = pd.DataFrame(results)
    print(f"\n--- CORRELATIONS: {analysis_level} ---")
    print(results_df.to_string(index=False))
    return results_df


def create_correlation_plots(df, analysis_level):
    """Save Pearson and Spearman matrices with a common color scale."""
    level_name = analysis_level.lower().replace(" ", "_")
    labels = [c.replace("doctor", "Doctor ") for c in SCORE_COLUMNS]
    for method in ("pearson", "spearman"):
        matrix = df[SCORE_COLUMNS].corr(method=method)
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(labels)), labels=labels)
        ax.set_yticks(range(len(labels)), labels=labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = matrix.iloc[i, j]
                ax.text(j, i, f"{value:.3f}", ha="center", va="center",
                        color="white" if abs(value) > 0.75 else "black")
        ax.set_title(f"{method.capitalize()} Correlation Matrix\n{analysis_level}")
        fig.colorbar(image, ax=ax, label="Correlation")
        fig.tight_layout()
        output_path = FIGURES_DIR / f"{method}_correlation_{level_name}.png"
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        print(f"Saved: {output_path}")


def run_bland_altman(df, analysis_level):
    """Calculate descriptive limits of agreement and save scatter plots."""
    results = []
    level_name = analysis_level.lower().replace(" ", "_")
    for doctor_a, doctor_b in combinations(SCORE_COLUMNS, 2):
        mean_scores = (df[doctor_a] + df[doctor_b]) / 2
        differences = df[doctor_a] - df[doctor_b]
        bias = differences.mean()
        sd_difference = differences.std(ddof=1)
        lower_loa = bias - 1.96 * sd_difference
        upper_loa = bias + 1.96 * sd_difference
        outside = (differences < lower_loa) | (differences > upper_loa)
        results.append({
            "analysis_level": analysis_level,
            "doctor_a": doctor_a, "doctor_b": doctor_b, "n": len(df),
            "bias": bias, "sd_difference": sd_difference,
            "lower_loa": lower_loa, "upper_loa": upper_loa,
            "loa_width": upper_loa - lower_loa,
            "outside_loa_count": int(outside.sum()),
            "outside_loa_percent": outside.mean() * 100,
        })
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(mean_scores, differences, alpha=0.35, s=12, color="steelblue")
        ax.axhline(bias, color="seagreen", label=f"Bias: {bias:.2f}")
        ax.axhline(upper_loa, color="darkorange", linestyle="--",
                   label=f"Upper LoA: {upper_loa:.2f}")
        ax.axhline(lower_loa, color="darkorange", linestyle="--",
                   label=f"Lower LoA: {lower_loa:.2f}")
        ax.axhline(0, color="gray", linestyle=":", label="Zero difference")
        ax.set_title(f"Bland-Altman: {doctor_a} vs {doctor_b}\n{analysis_level}")
        ax.set_xlabel("Mean of two expert scores")
        ax.set_ylabel(f"Score difference ({doctor_a} - {doctor_b})")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.tight_layout()
        output_path = FIGURES_DIR / (
            f"bland_altman_{doctor_a}_{doctor_b}_{level_name}.png"
        )
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        print(f"Saved: {output_path}")
    results_df = pd.DataFrame(results)
    print(f"\n--- BLAND-ALTMAN: {analysis_level} ---")
    print(results_df.round(4).to_string(index=False))
    return results_df


def save_results(results_df, filename):
    """Save numerical outputs without fixed-decimal rounding of p-values."""
    output_path = RESULTS_DIR / filename
    results_df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_scores()
    if df[["sequence_id", "source_record_group"]].isna().any().any():
        raise ValueError("Missing identifiers detected.")
    if df["sequence_id"].duplicated().any():
        raise ValueError("Duplicate sequence IDs detected.")
    if not np.isfinite(df[SCORE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite expert scores detected.")
    print(f"Loaded {len(df)} segments and {df['source_record_group'].nunique()} source groups.")
    save_results(check_score_ordering(df), "expert_score_ordering.csv")
    grouped_scores = df.groupby("source_record_group")[SCORE_COLUMNS].mean().reset_index()
    datasets = {"Segment Level": df, "Source Group Level": grouped_scores}
    friedman_results, wilcoxon_results = [], []
    correlation_results, bland_altman_results = [], []
    for level, analysis_df in datasets.items():
        friedman_results.append(run_friedman_test(analysis_df, level))
        wilcoxon_results.append(run_pairwise_wilcoxon(analysis_df, level))
        correlation_results.append(calculate_correlations(analysis_df, level))
        create_correlation_plots(analysis_df, level)
        bland_altman_results.append(run_bland_altman(analysis_df, level))
    print("\n--- SAVING STATISTICAL RESULTS ---")
    for frames, filename in (
        (friedman_results, "friedman_results.csv"),
        (wilcoxon_results, "wilcoxon_holm_results.csv"),
        (correlation_results, "correlation_results.csv"),
        (bland_altman_results, "bland_altman_results.csv"),
    ):
        save_results(pd.concat(frames, ignore_index=True), filename)
    print("\nNote: Zero p-values in the CTG results indicate numerical underflow.")
    print("Segment-level inference requires caution because segments may be dependent.")
    print("\nStage 2 statistical analysis completed successfully.")


if __name__ == "__main__":
    main()
