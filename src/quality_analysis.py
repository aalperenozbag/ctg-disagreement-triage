
from pathlib import Path
import ast

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "data" / "raw" /
    "CTG_dataset_Zenodo_revised.xlsx"
)

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHANNELS = ["fhr", "ua", "afm"]




df = pd.read_excel(INPUT_PATH)


def parse_signal(value):
    """Excel hücresindeki sinyali Python listesine çevirir."""

    if isinstance(value, str):
        value = ast.literal_eval(value)

    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError("Sinyal listesi okunamadı.")

    return np.array(
        [
            np.nan if x is None else float(x)
            for x in value
        ],
        dtype=float
    )


for channel in CHANNELS:
    df[channel] = df[channel].apply(parse_signal)



ratings = df[["doctor1", "doctor2", "doctor3"]].astype(float)

df["D_SD"] = ratings.std(axis=1, ddof=1)

df["D_B"] = (
    (ratings["doctor1"] - ratings["doctor2"]).abs()
    +
    (ratings["doctor1"] - ratings["doctor3"]).abs()
) / 2



def longest_run(mask):
    """True değerlerinin ardışık en uzun serisini bulur."""

    max_run = 0
    current_run = 0

    for value in mask:
        if value:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0

    return max_run


quality_rows = []

for channel in CHANNELS:

    for index, signal in enumerate(df[channel]):

        total = len(signal)

        missing_mask = np.isnan(signal)
        zero_mask = signal == 0
        if channel == "fhr":
            invalid_mask = (
                np.isfinite(signal)
                & ((signal < 50) | (signal > 210))
            )
        else:
            invalid_mask = (
                np.isfinite(signal)
                & ((signal == 255) | (signal < 0))
            )

        jump_mask = np.zeros(len(signal), dtype=bool)

        if channel == "fhr":
            valid_pairs = (
                np.isfinite(signal[:-1])
                & np.isfinite(signal[1:])
            )
            jump_mask[1:] = (
                valid_pairs
                & (np.abs(np.diff(signal)) > 25)
            )


        unavailable_mask = (
            missing_mask | zero_mask | invalid_mask
        )

        missing_ratio = missing_mask.sum() / total
        zero_ratio = zero_mask.sum() / total
        invalid_ratio = invalid_mask.sum() / total

        longest_missing = longest_run(unavailable_mask)

        quality_rows.append({
            "sequence_id": df.loc[index, "sequence_id"],
            "channel": channel,
            "missing_ratio": missing_ratio,
            "zero_ratio": zero_ratio,
            "invalid_ratio": invalid_ratio,
            "longest_missing_seconds": longest_missing,
            "longest_raw_nan_seconds": longest_run(missing_mask),
            "raw_invalid_count": int(invalid_mask.sum()),
            "raw_jump_count": int(jump_mask.sum()),
            "raw_artifact_candidate_count": int(
                (invalid_mask | jump_mask).sum()
            )
        })


quality_df = pd.DataFrame(quality_rows)

quality_df.to_csv(
    OUTPUT_DIR / "signal_quality.csv",
    index=False
)


print("\nKANAL BAZINDA KALİTE ÖZETİ")
print("=" * 60)

summary = quality_df.groupby("channel").agg({
    "missing_ratio": "mean",
    "zero_ratio": "mean",
    "invalid_ratio": "mean",
    "longest_missing_seconds": ["mean", "max"]
})

print(summary)


wide_quality = quality_df.pivot(
    index="sequence_id",
    columns="channel",
    values=[
        "missing_ratio",
        "zero_ratio",
        "invalid_ratio",
        "longest_missing_seconds"
    ]
)

wide_quality.columns = [
    f"{metric}_{channel}"
    for metric, channel in wide_quality.columns
]

wide_quality = wide_quality.reset_index()

analysis_df = df[
    ["sequence_id", "D_SD", "D_B"]
].merge(
    wide_quality,
    on="sequence_id"
)

quality_metrics = [
    column for column in analysis_df.columns
    if column not in ["sequence_id", "D_SD", "D_B"]
]

correlation_rows = []

for metric in quality_metrics:

    for target in ["D_SD", "D_B"]:

        valid = analysis_df[[metric, target]].dropna()

        if (
            len(valid) < 3
            or valid[metric].nunique() < 2
            or valid[target].nunique() < 2
        ):
            rho = np.nan
            p_value = np.nan
        else:
            result = spearmanr(
                valid[metric],
                valid[target]
            )

            rho = result.statistic
            p_value = result.pvalue

        correlation_rows.append({
            "quality_metric": metric,
            "disagreement_target": target,
            "sample_size": len(valid),
            "spearman_rho": rho,
            "p_value": p_value
        })


correlation_df = pd.DataFrame(correlation_rows)

correlation_df.to_csv(
    OUTPUT_DIR / "spearman_results.csv",
    index=False
)


print("\nSPEARMAN KORELASYON SONUÇLARI")
print("=" * 60)

print(
    correlation_df.to_string(index=False)
)

print("\nDosyalar kaydedildi:")
print(OUTPUT_DIR / "signal_quality.csv")
print(OUTPUT_DIR / "spearman_results.csv")

print("\nKalite ve korelasyon analizi tamamlandı.")
