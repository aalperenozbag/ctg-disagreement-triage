
from pathlib import Path
import pandas as pd
from scipy.stats import kruskal

BASE_DIR = Path(__file__).resolve().parent.parent

EXCEL_PATH = BASE_DIR / "data" / "raw" / "CTG_dataset_Zenodo_revised.xlsx"
QUALITY_PATH = BASE_DIR / "results" / "signal_quality.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

df = pd.read_excel(EXCEL_PATH)
quality = pd.read_csv(QUALITY_PATH)

ratings = df[["doctor1", "doctor2", "doctor3"]].astype(float)

df["D_SD"] = ratings.std(axis=1, ddof=1)

df["D_B"] = (
    (ratings["doctor1"] - ratings["doctor2"]).abs()
    + (ratings["doctor1"] - ratings["doctor3"]).abs()
) / 2

print("\nKalite dosyası sütunları:")
print(quality.columns.tolist())

print("\nKalite dosyasından ilk satırlar:")
print(quality.head())

quality["channel"] = quality["channel"].str.lower()

quality_wide = quality.pivot(
    index="sequence_id",
    columns="channel",
    values=[
        "missing_ratio",
        "zero_ratio",
        "invalid_ratio",
        "longest_missing_seconds"
    ]
)

quality_wide.columns = [
    f"{metric}_{channel}"
    for metric, channel in quality_wide.columns
]

quality_wide = quality_wide.reset_index()

data = df[
    ["sequence_id", "D_SD", "D_B"]
].merge(
    quality_wide,
    on="sequence_id",
    how="inner",
    validate="one_to_one"
)

print("\nBirleştirilen veri sayısı:", len(data))
print("Birleştirme sonrası sütunlar:")
print(data.columns.tolist())

def assign_missing_groups(series):
    """
    Segmentleri eksik veri oranına göre üç gruba ayırır.
    Aynı eksiklik oranına sahip segmentleri mümkün olduğunca
    aynı grupta tutar.
    """

    values = series.dropna()

    q1 = values.quantile(1 / 3)
    q2 = values.quantile(2 / 3)

    if q1 == q2:
        groups = pd.Series(index=series.index, dtype="object")
        groups.loc[series <= q1] = "Low"
        groups.loc[series > q1] = "High"
        return groups, q1, q2

    groups = pd.Series(index=series.index, dtype="object")

    groups.loc[series <= q1] = "Low"
    groups.loc[(series > q1) & (series <= q2)] = "Medium"
    groups.loc[series > q2] = "High"

    return groups, q1, q2

summary_rows = []
test_rows = []

channels = ["fhr", "ua", "afm"]
targets = ["D_SD", "D_B"]

for channel in channels:

    missing_column = f"missing_ratio_{channel}"

    if missing_column not in data.columns:
        print(f"Eksik sütun: {missing_column}")
        continue

    groups, q1, q2 = assign_missing_groups(
        data[missing_column]
    )

    data[f"{channel}_missing_group"] = groups

    print(f"\n{'=' * 50}")
    print(f"{channel.upper()} ANALİZİ")
    print(f"1/3 quantile: {q1:.4f}")
    print(f"2/3 quantile: {q2:.4f}")

    for target in targets:

        valid = data[
            [f"{channel}_missing_group", target]
        ].dropna()

        grouped = []

        for group_name in ["Low", "Medium", "High"]:

            group_data = valid[
                valid[f"{channel}_missing_group"] == group_name
            ][target]

            if len(group_data) == 0:
                continue

            grouped.append(group_data)

            summary_rows.append({
                "channel": channel.upper(),
                "target": target,
                "missing_group": group_name,
                "count": len(group_data),
                "mean": group_data.mean(),
                "median": group_data.median(),
                "std": group_data.std(),
                "q25": group_data.quantile(0.25),
                "q75": group_data.quantile(0.75)
            })

            print(
                f"{target} | {group_name}: "
                f"n={len(group_data)}, "
                f"median={group_data.median():.3f}, "
                f"mean={group_data.mean():.3f}"
            )

        if len(grouped) >= 2:
            statistic, p_value = kruskal(*grouped)

            test_rows.append({
                "channel": channel.upper(),
                "target": target,
                "kruskal_statistic": statistic,
                "p_value": p_value,
                "number_of_groups": len(grouped)
            })

            print(
                f"{target} Kruskal-Wallis: "
                f"H={statistic:.3f}, p={p_value:.6g}"
            )


afm_column = "missing_ratio_afm"

afm_data = data[
    data[afm_column] < 1.0
].copy()

print("\n" + "=" * 50)
print("AFM SENSITIVITY ANALYSIS")
print("Tamamen eksik AFM segmentleri çıkarıldı.")
print("Kalan segment sayısı:", len(afm_data))

if len(afm_data) > 0:

    groups, q1, q2 = assign_missing_groups(
        afm_data[afm_column]
    )

    afm_data["afm_missing_group"] = groups

    for target in targets:

        grouped = []

        for group_name in ["Low", "Medium", "High"]:

            group_values = afm_data.loc[
                afm_data["afm_missing_group"] == group_name,
                target
            ].dropna()

            if len(group_values) == 0:
                continue

            grouped.append(group_values)

            print(
                f"{target} | {group_name}: "
                f"n={len(group_values)}, "
                f"median={group_values.median():.3f}, "
                f"mean={group_values.mean():.3f}"
            )

        if len(grouped) >= 2:

            statistic, p_value = kruskal(*grouped)

            print(
                f"{target} Kruskal-Wallis: "
                f"H={statistic:.3f}, p={p_value:.6g}"
            )


summary_df = pd.DataFrame(summary_rows)
tests_df = pd.DataFrame(test_rows)

summary_path = RESULTS_DIR / "signal_strata_summary.csv"
tests_path = RESULTS_DIR / "signal_strata_tests.csv"

summary_df.to_csv(summary_path, index=False)
tests_df.to_csv(tests_path, index=False)

print("\nAnaliz tamamlandı.")
print("Grup özeti:", summary_path)
print("İstatistiksel testler:", tests_path)
