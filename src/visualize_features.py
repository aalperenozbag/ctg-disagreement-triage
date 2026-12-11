
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURE_PATH = BASE_DIR / "data" / "processed" / "features.csv"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

features = pd.read_csv(FEATURE_PATH)

sns.set_theme(style="whitegrid")

print("Feature dataset shape:", features.shape)


def save_figure(filename):
    output_path = FIGURE_DIR / filename

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output_path)


# --------------------------------------------------
# 2. FHR MEAN DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))
sns.histplot(features["fhr_mean"].dropna(), bins=40, kde=True)

plt.title("Distribution of Mean FHR Across CTG Segments")
plt.xlabel("Mean FHR (bpm)")
plt.ylabel("Number of Segments")

save_figure("01_fhr_mean_distribution.png")


# --------------------------------------------------
# 3. FHR STANDARD DEVIATION
# --------------------------------------------------

plt.figure(figsize=(10, 6))
sns.histplot(features["fhr_std"].dropna(), bins=40, kde=True)

plt.title("Distribution of FHR Standard Deviation")
plt.xlabel("FHR Standard Deviation (bpm)")
plt.ylabel("Number of Segments")

save_figure("02_fhr_std_distribution.png")



# --------------------------------------------------
# 4. FHR MINIMUM AND MAXIMUM - HEXBIN
# --------------------------------------------------

plt.figure(figsize=(10, 6))

hex_plot = plt.hexbin(
    features["fhr_min"],
    features["fhr_max"],
    gridsize=40,
    mincnt=1,
    bins="log",
    cmap="Blues"
)

plt.colorbar(hex_plot, label="Number of Segments (log scale)")

plt.title("Density of FHR Minimum vs Maximum")
plt.xlabel("Minimum FHR (bpm)")
plt.ylabel("Maximum FHR (bpm)")

save_figure("03_fhr_min_max_hexbin.png")

# --------------------------------------------------
# 5. FHR VALUE DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    features["fhr_q05"].dropna(),
    bins=40,
    alpha=0.6,
    label="5th Percentile"
)

plt.hist(
    features["fhr_q95"].dropna(),
    bins=40,
    alpha=0.6,
    label="95th Percentile"
)

plt.title("Distribution of FHR 5th and 95th Percentiles")
plt.xlabel("FHR (bpm)")
plt.ylabel("Number of Segments")
plt.legend()

save_figure("04_fhr_percentile_distribution.png")


# --------------------------------------------------
# 6. FHR MISSING RATIO
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    features["fhr_missing_ratio"] * 100,
    bins=30,
    kde=True
)

plt.title("Distribution of FHR Missing Ratios")
plt.xlabel("Missing Samples (%)")
plt.ylabel("Number of Segments")

save_figure("05_fhr_missing_ratio.png")


# --------------------------------------------------
# 7. UA MEAN DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    features["ua_mean"].dropna(),
    bins=40,
    kde=True
)

plt.title("Distribution of Mean UA Across CTG Segments")
plt.xlabel("Mean UA (dataset units)")
plt.ylabel("Number of Segments")

save_figure("06_ua_mean_distribution.png")


# --------------------------------------------------
# 8. UA STANDARD DEVIATION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    features["ua_std"].dropna(),
    bins=40,
    kde=True
)

plt.title("Distribution of UA Standard Deviation")
plt.xlabel("UA Standard Deviation (dataset units)")
plt.ylabel("Number of Segments")

save_figure("07_ua_std_distribution.png")



# --------------------------------------------------
# 9. UA MISSING RATIO - OUTLIER IDENTIFICATION
# --------------------------------------------------

ua_missing_percent = features["ua_missing_ratio"] * 100

normal_segments = ua_missing_percent[ua_missing_percent < 100]
fully_missing_segments = features[
    features["ua_missing_ratio"] == 1
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Normal segmentlerin dağılımı
sns.histplot(
    normal_segments,
    bins=30,
    ax=axes[0]
)

axes[0].set_title("UA Missing Ratio Distribution")
axes[0].set_xlabel("Missing Samples (%)")
axes[0].set_ylabel("Number of Segments")

# Tamamen eksik segmentler
axes[1].bar(
    ["Completely Missing"],
    [len(fully_missing_segments)]
)

axes[1].set_title("Fully Missing UA Segments")
axes[1].set_ylabel("Number of Segments")

for _, segment in fully_missing_segments.iterrows():
    axes[1].text(
        0,
        1.02,
        f"Segment index: {int(segment['segment_index'])}\n100% missing",
        ha="center",
        transform=axes[1].get_xaxis_transform()
    )

fig.suptitle("UA Missing Data Analysis")

save_figure("08_ua_missing_ratio.png")


# --------------------------------------------------
# 10. UA CONSTANT REGION DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    features["ua_max_constant_run_s"],
    bins=40
)

plt.title("Distribution of Maximum UA Constant-Run Duration")
plt.xlabel("Maximum Constant-Run Duration (seconds)")
plt.ylabel("Number of Segments")

save_figure("09_ua_constant_run_distribution.png")


# --------------------------------------------------
# 11. FHR-UA FEATURE CORRELATION
# --------------------------------------------------


plt.figtext(
    0.5,
    -0.02,
    "Note: Missing and interpolated ratios are mathematically related, "
    "because interpolation fills a subset of originally missing samples. "
    "Their correlation should not be interpreted as an independent "
    "biological relationship.",
    ha="center",
    fontsize=9,
    wrap=True
)


correlation_columns = [
    "fhr_mean",
    "fhr_std",
    "fhr_missing_ratio",
    "fhr_interpolated_ratio",
    "ua_mean",
    "ua_std",
    "ua_missing_ratio",
    "ua_interpolated_ratio",
]

correlation_matrix = features[
    correlation_columns
].corr(method="spearman")

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    center=0,
    square=True
)

plt.title("Spearman Correlation Between FHR and UA Features")

save_figure("10_fhr_ua_correlation.png")


# --------------------------------------------------
# 12. COMPLETION
# --------------------------------------------------

print("\n--------------------------------")
print("VISUALIZATION COMPLETED")
print("--------------------------------")

print("Total figures:", 10)
print("Output directory:", FIGURE_DIR)
