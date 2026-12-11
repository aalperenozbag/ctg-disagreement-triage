
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. DOSYA YOLLARI
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"

PROCESSED_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "firat_ctg_preprocessed.pkl"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "features.csv"
)


# --------------------------------------------------
# 2. VERİLERİ YÜKLE
# --------------------------------------------------

with open(RAW_PATH, "rb") as file:
    raw_data = pickle.load(file)

with open(PROCESSED_PATH, "rb") as file:
    processed_data = pickle.load(file)

raw_signals = raw_data["signals"]
signals = processed_data["signals"]
masks = processed_data["masks"]

raw_fhr = raw_signals["fhr"]
raw_ua = raw_signals["ua"]

fhr = signals["fhr"]
ua = signals["ua"]

print("Veri setleri yüklendi.")


# --------------------------------------------------
# 3. TEMEL İSTATİSTİKLER
# --------------------------------------------------

def calculate_statistics(signal, prefix):
    values = signal[np.isfinite(signal)]

    if len(values) == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_median": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_range": np.nan,
            f"{prefix}_q05": np.nan,
            f"{prefix}_q25": np.nan,
            f"{prefix}_q75": np.nan,
            f"{prefix}_q95": np.nan,
            f"{prefix}_iqr": np.nan,
            f"{prefix}_mad": np.nan,
            f"{prefix}_cv": np.nan,
        }

    mean = np.mean(values)
    std = np.std(values)

    q05, q25, q75, q95 = np.percentile(
        values, [5, 25, 75, 95]
    )

    return {
        f"{prefix}_mean": mean,
        f"{prefix}_median": np.median(values),
        f"{prefix}_std": std,
        f"{prefix}_min": np.min(values),
        f"{prefix}_max": np.max(values),
        f"{prefix}_range": np.max(values) - np.min(values),
        f"{prefix}_q05": q05,
        f"{prefix}_q25": q25,
        f"{prefix}_q75": q75,
        f"{prefix}_q95": q95,
        f"{prefix}_iqr": q75 - q25,
        f"{prefix}_mad": np.median(
            np.abs(values - np.median(values))
        ),
        f"{prefix}_cv": (
            std / abs(mean) if mean != 0 else np.nan
        ),
    }


# --------------------------------------------------
# 4. ARDIŞIK ÖRNEK FARKLARI
# --------------------------------------------------

def calculate_difference_features(signal, prefix):
    valid_pairs = (
        np.isfinite(signal[:-1])
        & np.isfinite(signal[1:])
    )

    differences = np.diff(signal)[valid_pairs]
    absolute_differences = np.abs(differences)

    if len(differences) == 0:
        return {
            f"{prefix}_mean_abs_diff": np.nan,
            f"{prefix}_max_abs_diff": np.nan,
        }

    return {
        f"{prefix}_mean_abs_diff": np.mean(
            absolute_differences
        ),
        f"{prefix}_max_abs_diff": np.max(
            absolute_differences
        ),
    }


# --------------------------------------------------
# 5. UA SABİT BÖLGE ANALİZİ
# --------------------------------------------------

def calculate_constant_run_features(signal):
    runs = []
    current_length = 0
    previous_value = None

    for value in signal:
        if not np.isfinite(value):
            if current_length > 0:
                runs.append(current_length)

            current_length = 0
            previous_value = None
            continue

        if current_length == 0:
            current_length = 1
            previous_value = value

        elif value == previous_value:
            current_length += 1

        else:
            runs.append(current_length)
            current_length = 1
            previous_value = value

    if current_length > 0:
        runs.append(current_length)

    return {
        "ua_constant_runs_ge10s": sum(
            length >= 10 for length in runs
        ),
        "ua_constant_runs_ge30s": sum(
            length >= 30 for length in runs
        ),
        "ua_constant_runs_ge60s": sum(
            length >= 60 for length in runs
        ),
        "ua_max_constant_run_s": (
            max(runs) if runs else 0
        ),
    }


# --------------------------------------------------
# 6. HER SEGMENT İÇİN ÖZELLİK ÇIKAR
# --------------------------------------------------

feature_rows = []

for i in range(fhr.shape[0]):

    row = {
        "segment_index": i
    }

    # FHR istatistikleri: 13 özellik
    row.update(
        calculate_statistics(fhr[i], "fhr")
    )

    # FHR ardışık farkları: 2 özellik
    row.update(
        calculate_difference_features(fhr[i], "fhr")
    )

    # FHR ek özellikleri: 9 özellik
    valid_fhr = fhr[i][np.isfinite(fhr[i])]

    valid_pairs = (
        np.isfinite(fhr[i][:-1])
        & np.isfinite(fhr[i][1:])
    )

    fhr_differences = np.abs(
        np.diff(fhr[i])[valid_pairs]
    )

    row.update({
        "fhr_std_diff": (
            np.std(fhr_differences)
            if len(fhr_differences) > 0 else np.nan
        ),
        "fhr_pct_diff_gt25": (
            np.mean(fhr_differences > 25) * 100
            if len(fhr_differences) > 0 else np.nan
        ),
        "fhr_pct_below110": (
            np.mean(valid_fhr < 110) * 100
            if len(valid_fhr) > 0 else np.nan
        ),
        "fhr_pct_110_160": (
            np.mean(
                (valid_fhr >= 110) & (valid_fhr <= 160)
            ) * 100
            if len(valid_fhr) > 0 else np.nan
        ),
        "fhr_pct_above160": (
            np.mean(valid_fhr > 160) * 100
            if len(valid_fhr) > 0 else np.nan
        ),
        "fhr_missing_ratio": np.mean(
            ~np.isfinite(raw_fhr[i])
        ),
        "fhr_interpolated_ratio": np.mean(
            masks["fhr_interpolated"][i]
        ),
        "fhr_raw_outlier_ratio": np.mean(
            masks["fhr_raw_outliers"][i]
        ),
        "fhr_processed_outlier_ratio": np.mean(
            masks["fhr_processed_outliers"][i]
        ),
    })

    # UA istatistikleri: 13 özellik
    ua_statistics = calculate_statistics(ua[i], "ua")

    # UA için yalnızca seçilen 8 temel istatistiği tutuyoruz
    row.update({
        "ua_mean": ua_statistics["ua_mean"],
        "ua_median": ua_statistics["ua_median"],
        "ua_std": ua_statistics["ua_std"],
        "ua_min": ua_statistics["ua_min"],
        "ua_max": ua_statistics["ua_max"],
        "ua_range": ua_statistics["ua_range"],
        "ua_q05": ua_statistics["ua_q05"],
        "ua_q95": ua_statistics["ua_q95"],
    })

    # UA ardışık farkları: 2 özellik
    row.update(
        calculate_difference_features(ua[i], "ua")
    )

    # UA sabit bölgeleri: 4 özellik
    row.update(
        calculate_constant_run_features(raw_ua[i])
    )

    # UA kalite bilgileri: 2 özellik
    row["ua_missing_ratio"] = np.mean(
        ~np.isfinite(raw_ua[i])
    )

    row["ua_interpolated_ratio"] = np.mean(
        ~np.isfinite(raw_ua[i]) & np.isfinite(ua[i])
    )

    feature_rows.append(row)


# --------------------------------------------------
# 7. CSV OLARAK KAYDET
# --------------------------------------------------

features_df = pd.DataFrame(feature_rows)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

features_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# --------------------------------------------------
# 8. SONUÇLARI KONTROL ET
# --------------------------------------------------

print("\n--- FEATURE EXTRACTION RESULTS ---")

print("Segment sayısı:", len(features_df))
print("Özellik sayısı:", len(features_df.columns) - 1)

print("\nCSV shape:", features_df.shape)
print("Kaydedilen dosya:", OUTPUT_PATH)

print("\nİlk 5 satır:")
print(features_df.head())

print("\nEksik özellik değerleri:")
print(features_df.isna().sum())

print("\nFeature extraction tamamlandı.")

# UA sinyalinde tamamen eksik segmentleri bul
all_missing_ua = []

for i in range(raw_ua.shape[0]):
    if not np.any(np.isfinite(raw_ua[i])):
        all_missing_ua.append(i)

print("\n--- ALL-MISSING UA SEGMENTS ---")
print("Segment indeksleri:", all_missing_ua)
print("Toplam:", len(all_missing_ua))