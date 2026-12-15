
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.stats import kruskal


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

with open(DATA_PATH, "rb") as file:
    data = pickle.load(file)

signals = data["signals"]
metadata = data["metadata"].copy()

print("Dataset loaded successfully.")
print("Number of segments:", len(metadata))


# --------------------------------------------------
# 3. CALCULATE DOCTOR DISAGREEMENT
# --------------------------------------------------

doctor_columns = ["doctor1", "doctor2", "doctor3"]

metadata["D_SD"] = metadata[doctor_columns].std(
    axis=1,
    ddof=1
)

# Preserve the D_B definition used in the previous
# quality analysis: doctor 1 compared with doctors 2 and 3.
metadata["D_B"] = (
    (
        (metadata["doctor1"] - metadata["doctor2"]).abs()
        +
        (metadata["doctor1"] - metadata["doctor3"]).abs()
    ) / 2
)


# --------------------------------------------------
# 4. BENJAMINI-HOCHBERG CORRECTION
# --------------------------------------------------

def benjamini_hochberg(p_values):
    p_values = np.asarray(p_values, dtype=float)

    adjusted = np.full(len(p_values), np.nan)
    valid_indices = np.where(np.isfinite(p_values))[0]

    if len(valid_indices) == 0:
        return adjusted

    valid_p = p_values[valid_indices]
    order = np.argsort(valid_p)
    sorted_p = valid_p[order]

    m = len(sorted_p)

    sorted_adjusted = sorted_p * m / np.arange(1, m + 1)
    sorted_adjusted = np.minimum.accumulate(
        sorted_adjusted[::-1]
    )[::-1]

    sorted_adjusted = np.clip(sorted_adjusted, 0, 1)

    adjusted[valid_indices[order]] = sorted_adjusted

    return adjusted


# --------------------------------------------------
# 5. CREATE MISSINGNESS GROUPS
# --------------------------------------------------

def create_missingness_groups(missing_ratio):

    valid = missing_ratio.dropna()

    if valid.nunique() < 2:
        return pd.Series(
            index=missing_ratio.index,
            dtype="object"
        )

    codes, bin_edges = pd.qcut(
        valid,
        q=3,
        labels=False,
        retbins=True,
        duplicates="drop"
    )

    number_of_groups = len(bin_edges) - 1

    if number_of_groups == 3:
        labels = ["Low", "Medium", "High"]
    elif number_of_groups == 2:
        labels = ["Low", "High"]
    else:
        labels = ["Single"]

    group_labels = codes.map(
        lambda code: labels[int(code)]
    )

    result = pd.Series(
        index=missing_ratio.index,
        dtype="object"
    )

    result.loc[valid.index] = group_labels

    return result


# --------------------------------------------------
# 6. KRUSKAL-WALLIS ANALYSIS
# --------------------------------------------------

test_results = []
summary_results = []

channels = ["fhr", "ua", "afm"]
disagreement_metrics = ["D_SD", "D_B"]

for channel in channels:

    signal = np.asarray(signals[channel], dtype=float)

    # Calculate missing ratio from the original signal.
    missing_ratio = np.mean(~np.isfinite(signal), axis=1)

    analysis = metadata.copy()

    analysis["missing_ratio"] = missing_ratio

    # AFM segments with no observed values are excluded.
    excluded_all_missing = 0

    if channel == "afm":
        excluded_all_missing = int(
            (analysis["missing_ratio"] == 1.0).sum()
        )

        analysis = analysis[
            analysis["missing_ratio"] < 1.0
        ].copy()

    analysis["missingness_group"] = (
        create_missingness_groups(
            analysis["missing_ratio"]
        )
    )

    analysis = analysis.dropna(
        subset=[
            "missingness_group",
            "D_SD",
            "D_B"
        ]
    )

    print("\n" + "=" * 55)
    print(f"CHANNEL: {channel.upper()}")
    print("Excluded completely missing AFM segments:",
          excluded_all_missing)
    print("=" * 55)

    group_counts = (
        analysis["missingness_group"]
        .value_counts()
        .to_dict()
    )

    print("Group sizes:", group_counts)

    for metric in disagreement_metrics:

        groups = []
        group_names = []

        for group_name in ["Low", "Medium", "High"]:

            values = analysis.loc[
                analysis["missingness_group"] == group_name,
                metric
            ].dropna()

            if len(values) > 0:
                groups.append(values.to_numpy())
                group_names.append(group_name)

                summary_results.append({
                    "channel": channel,
                    "metric": metric,
                    "group": group_name,
                    "n": len(values),
                    "median": values.median(),
                    "q1": values.quantile(0.25),
                    "q3": values.quantile(0.75)
                })

        if len(groups) < 2:
            print(f"{metric}: Not enough groups for testing.")
            continue

        if any(len(group) == 0 for group in groups):
            continue

        h_statistic, p_value = kruskal(*groups)

        total_n = sum(len(group) for group in groups)
        number_of_groups = len(groups)

        # Epsilon-squared effect size
        epsilon_squared = (
            h_statistic - number_of_groups + 1
        ) / (total_n - number_of_groups)

        epsilon_squared = max(0, epsilon_squared)

        test_results.append({
            "channel": channel,
            "metric": metric,
            "groups_compared": ", ".join(group_names),
            "n_total": total_n,
            "H_statistic": h_statistic,
            "p_value": p_value,
            "epsilon_squared": epsilon_squared,
            "excluded_all_missing": excluded_all_missing
        })

        print(f"\nMetric: {metric}")
        print(f"H statistic: {h_statistic:.4f}")
        print(f"p-value: {p_value:.6g}")
        print(f"Epsilon squared: {epsilon_squared:.4f}")


# --------------------------------------------------
# 7. MULTIPLE TEST CORRECTION
# --------------------------------------------------

tests_df = pd.DataFrame(test_results)
summary_df = pd.DataFrame(summary_results)

if not tests_df.empty:

    tests_df["p_adjusted_BH"] = benjamini_hochberg(
        tests_df["p_value"].to_numpy()
    )

    tests_df["significant_BH_0.05"] = (
        tests_df["p_adjusted_BH"] < 0.05
    )

    print("\n\nFINAL TEST RESULTS")
    print(tests_df.to_string(index=False))


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

summary_path = RESULTS_DIR / "signal_strata_summary.csv"
tests_path = RESULTS_DIR / "signal_strata_tests.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

tests_df.to_csv(
    tests_path,
    index=False
)

print("\nResults saved:")
print(summary_path)
print(tests_path)

print("\nAnalysis completed.")
