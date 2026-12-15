
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm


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

doctor_columns = ["doctor1", "doctor2", "doctor3"]

metadata["D_SD"] = metadata[doctor_columns].std(
    axis=1, ddof=1
)

metadata["D_B"] = (
    (
        (metadata["doctor1"] - metadata["doctor2"]).abs()
        +
        (metadata["doctor1"] - metadata["doctor3"]).abs()
    ) / 2
)


# --------------------------------------------------
# 3. CREATE MISSINGNESS GROUPS
# --------------------------------------------------

def create_missingness_groups(missing_ratio):

    valid = missing_ratio.dropna()

    if valid.nunique() < 2:
        return pd.Series(index=missing_ratio.index, dtype="object")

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

    result = pd.Series(index=missing_ratio.index, dtype="object")

    result.loc[valid.index] = codes.map(
        lambda code: labels[int(code)]
    )

    return result


# --------------------------------------------------
# 4. HOLM CORRECTION
# --------------------------------------------------

def holm_correction(p_values):

    p_values = np.asarray(p_values, dtype=float)

    m = len(p_values)
    order = np.argsort(p_values)

    adjusted = np.empty(m)
    running_max = 0

    for rank, index in enumerate(order):
        value = (m - rank) * p_values[index]
        running_max = max(running_max, value)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


# --------------------------------------------------
# 5. DUNN POST-HOC TEST
# --------------------------------------------------

def dunn_test(data, group_column, value_column):

    clean = data[[group_column, value_column]].dropna()

    groups = ["Low", "Medium", "High"]

    clean = clean[
        clean[group_column].isin(groups)
    ].copy()

    group_values = {
        name: clean.loc[
            clean[group_column] == name,
            value_column
        ].to_numpy()
        for name in groups
    }

    group_values = {
        name: values
        for name, values in group_values.items()
        if len(values) > 0
    }

    if len(group_values) < 3:
        print("Three groups are not available.")
        return []

    all_values = clean[value_column].to_numpy()
    all_ranks = rankdata(all_values)

    clean["rank"] = all_ranks

    total_n = len(clean)

    # Tie correction
    _, tie_counts = np.unique(
        all_values,
        return_counts=True
    )

    tie_sum = np.sum(tie_counts ** 3 - tie_counts)

    tie_correction = (
        1 - tie_sum / (total_n ** 3 - total_n)
    )

    if tie_correction <= 0:
        raise ValueError("Invalid tie correction.")

    rank_means = {
        name: clean.loc[
            clean[group_column] == name,
            "rank"
        ].mean()
        for name in group_values
    }

    results = []

    comparisons = [
        ("Low", "Medium"),
        ("Low", "High"),
        ("Medium", "High")
    ]

    for group1, group2 in comparisons:

        if group1 not in group_values or group2 not in group_values:
            continue

        n1 = len(group_values[group1])
        n2 = len(group_values[group2])

        mean_rank_difference = (
            rank_means[group1] - rank_means[group2]
        )

        variance = (
            total_n * (total_n + 1) / 12
        ) * (
            1 / n1 + 1 / n2
        ) * tie_correction

        z_statistic = (
            mean_rank_difference / np.sqrt(variance)
        )

        p_value = 2 * norm.sf(abs(z_statistic))

        results.append({
            "comparison": f"{group1} vs {group2}",
            "group1": group1,
            "group2": group2,
            "n1": n1,
            "n2": n2,
            "mean_rank_difference": mean_rank_difference,
            "z_statistic": z_statistic,
            "p_value": p_value
        })

    adjusted = holm_correction(
        [result["p_value"] for result in results]
    )

    for result, adjusted_p in zip(results, adjusted):
        result["p_adjusted_Holm"] = adjusted_p
        result["significant_0.05"] = adjusted_p < 0.05

    return results


# --------------------------------------------------
# 6. RUN ANALYSIS
# --------------------------------------------------

all_results = []

for channel in ["fhr", "ua", "afm"]:

    signal = np.asarray(signals[channel], dtype=float)

    missing_ratio = np.mean(
        ~np.isfinite(signal),
        axis=1
    )

    analysis = metadata.copy()
    analysis["missing_ratio"] = missing_ratio

    excluded = 0

    if channel == "afm":

        excluded = int(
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

    print("\n" + "=" * 60)
    print(f"CHANNEL: {channel.upper()}")
    print("Excluded completely missing segments:", excluded)
    print(
        "Group sizes:",
        analysis["missingness_group"].value_counts().to_dict()
    )
    print("=" * 60)

    if analysis["missingness_group"].nunique() < 3:
        print("Post-hoc test skipped: fewer than three groups.")
        continue

    for metric in ["D_SD", "D_B"]:

        print(f"\nMetric: {metric}")

        results = dunn_test(
            analysis,
            "missingness_group",
            metric
        )

        for result in results:

            result["channel"] = channel
            result["metric"] = metric

            all_results.append(result)

            print(
                f"{result['comparison']}: "
                f"Z={result['z_statistic']:.4f}, "
                f"p={result['p_value']:.6g}, "
                f"Holm p={result['p_adjusted_Holm']:.6g}, "
                f"Significant={result['significant_0.05']}"
            )


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

output_path = (
    RESULTS_DIR / "dunn_posthoc_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\n" + "=" * 60)
print("DUNN POST-HOC ANALYSIS COMPLETED")
print("=" * 60)

print("\nResults:")
print(results_df.to_string(index=False))

print("\nSaved to:")
print(output_path)
