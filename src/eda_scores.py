
"""Exploratory data analysis of CTG expert scores."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "CTG_dataset_Zenodo_revised.xlsx"
FIGURES_DIR = PROJECT_ROOT / "figures" / "stage-2"
RESULTS_DIR = PROJECT_ROOT / "results" / "stage-2"

# Columns required for expert score analysis
SCORE_COLUMNS = ["doctor1", "doctor2", "doctor3"]

SELECTED_COLUMNS = [
    "sequence_id",
    "source_record_group",
    "doctor1",
    "doctor2",
    "doctor3",
    "doctoravg",
]


def load_scores():
    """Load expert scores and identifiers from the workbook."""
    df = pd.read_excel(
        DATA_PATH,
        usecols=SELECTED_COLUMNS,
        engine="openpyxl",
    )
    return df


def check_data_quality(df):
    """Check identifiers, missing values and expert scores."""

    print("\n--- DATA QUALITY CHECK ---")

    # Missing values
    print("\nMissing values per column:")
    print(df.isna().sum())

    # Identifier checks
    print("\nDuplicate sequence IDs:")
    print(df["sequence_id"].duplicated().sum())

    print("\nUnique sequence IDs:")
    print(df["sequence_id"].nunique())

    print("\nUnique source record groups:")
    print(df["source_record_group"].nunique())

    # Score validity checks
    score_columns = SCORE_COLUMNS + ["doctoravg"]

    print("\nInfinite values per score column:")
    print(np.isinf(df[score_columns]).sum())

    # Observed score ranges
    print("\nMinimum and maximum scores:")
    print(df[score_columns].agg(["min", "max"]))

    # Validate the provided average score
    calculated_avg = df[SCORE_COLUMNS].mean(
        axis=1,
        skipna=False,
    )

    valid_rows = (
        np.isfinite(df[score_columns]).all(axis=1)
    )

    avg_difference = (
        calculated_avg - df["doctoravg"]
    ).abs()

    matching_avg = np.isclose(
        calculated_avg[valid_rows],
        df.loc[valid_rows, "doctoravg"],
        atol=1e-6,
        rtol=0,
    )

    print("\n--- DOCTOR AVERAGE VALIDATION ---")

    print("Rows checked:", valid_rows.sum())
    print("Rows excluded:", (~valid_rows).sum())
    print("Matching averages:", matching_avg.sum())
    print("Mismatching averages:", (~matching_avg).sum())

    print(
        "Maximum absolute difference:",
        avg_difference[valid_rows].max(),
    )


def calculate_descriptive_statistics(df):
    """Calculate descriptive statistics for expert scores."""

    score_columns = SCORE_COLUMNS + ["doctoravg"]

    statistics = df[score_columns].describe().T

    statistics = statistics.rename(
        columns={
            "25%": "q1",
            "50%": "median",
            "75%": "q3",
        }
    )

    statistics["range"] = (
        statistics["max"] - statistics["min"]
    )

    statistics["iqr"] = (
        statistics["q3"] - statistics["q1"]
    )

    statistics["count"] = statistics["count"].astype(int)

    print("\n--- DESCRIPTIVE STATISTICS ---")
    print(statistics.round(3).to_string())

    return statistics


def create_histograms(df):
    """Create individual and comparative expert score histograms."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    colors = {
        "doctor1": "steelblue",
        "doctor2": "darkorange",
        "doctor3": "seagreen",
    }

    labels = {
        "doctor1": "Doctor 1",
        "doctor2": "Doctor 2",
        "doctor3": "Doctor 3",
    }

    # Common bin edges for fair comparison
    bins = np.arange(0, 105, 5)

    # Individual histograms
    for column in SCORE_COLUMNS:

        scores = df[column]

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.hist(
            scores,
            bins=bins,
            color=colors[column],
            edgecolor="black",
            alpha=0.8,
        )

        ax.axvline(
            scores.mean(),
            color="red",
            linestyle="--",
            label=f"Mean: {scores.mean():.2f}",
        )

        ax.axvline(
            scores.median(),
            color="black",
            linestyle=":",
            label=f"Median: {scores.median():.2f}",
        )

        ax.set_title(f"{labels[column]} Score Distribution")
        ax.set_xlabel("Expert Score")
        ax.set_ylabel("Frequency")
        ax.set_xlim(0, 100)

        ax.legend()
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()

        output_path = (
            FIGURES_DIR / f"{column}_histogram.png"
        )

        fig.savefig(output_path, dpi=300)
        plt.close(fig)

        print(f"Saved: {output_path}")

    # Comparative histogram
    fig, ax = plt.subplots(figsize=(10, 6))

    for column in SCORE_COLUMNS:

        ax.hist(
            df[column],
            bins=bins,
            color=colors[column],
            alpha=0.4,
            edgecolor=colors[column],
            label=labels[column],
        )

    ax.set_title("Comparison of Expert Score Distributions")
    ax.set_xlabel("Expert Score")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, 100)

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    output_path = (
        FIGURES_DIR / "doctor_scores_comparison.png"
    )

    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print(f"Saved: {output_path}")


def save_statistics(statistics):
    """Save descriptive statistics as a CSV file."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_path = (
        RESULTS_DIR / "descriptive_statistics.csv"
    )

    statistics.to_csv(
        output_path,
        index=True,
        index_label="expert",
        float_format="%.6f",
    )

    print(f"Saved: {output_path}")
 
def main():
    df = load_scores()

    print("Dataset shape:", df.shape)

    print("\nSelected columns:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head().to_string(index=False))

    print("\nData types:")
    print(df.dtypes)

    check_data_quality(df)
    statistics = calculate_descriptive_statistics(df)
    save_statistics(statistics)
    create_histograms(df)

if __name__ == "__main__":
    main()
