from additional_features import calculate_additional_features
from event_detection import (
    calculate_fhr_event_features,
    calculate_fhr_rate_features,
    get_valid_runs,
    detect_ua_candidates,
    calculate_ua_candidate_features,
)

from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import os
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from scipy.signal import find_peaks, savgol_filter


# --------------------------------------------------
# 1. DOSYA YOLLARI
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"

PROCESSED_PATH = (
    BASE_DIR / "data" / "processed" / "firat_ctg_preprocessed.pkl"
)

OUTPUT_PATH = BASE_DIR / "data" / "processed" / "features.csv"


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

metadata = raw_data["metadata"]

raw_fhr = raw_signals["fhr"]
raw_ua = raw_signals["ua"]

# --------------------------------------------------
# DOCTOR RATINGS INSPECTION
# --------------------------------------------------

print("\n--- DOCTOR RATINGS INSPECTION ---")

doctor_columns = ["doctor1", "doctor2", "doctor3", "doctoravg"]

print("\nVeri tipleri:")
print(metadata[doctor_columns].dtypes)

print("\nİstatistiksel özet:")
print(metadata[doctor_columns].describe())

print("\nİlk 20 kayıt:")
print(metadata[
    ["sequence_id", "doctor1", "doctor2", "doctor3", "doctoravg"]
].head(20))

for column in doctor_columns:
    print(f"\n{column} dağılımı:")
    print(metadata[column].value_counts(dropna=False).sort_index())

print("RAW UA SHAPE:", raw_ua.shape)
print("RAW UA TYPE:", type(raw_ua))
raw_afm = raw_signals["afm"]

fhr = signals["fhr"]
ua = signals["ua"]


# --------------------------------------------------
# 3. VERİ KONTROLLERİ
# --------------------------------------------------

if len(metadata) != fhr.shape[0]:
    raise ValueError("Metadata ve FHR satır sayıları eşleşmiyor!")

if len(metadata) != ua.shape[0]:
    raise ValueError("Metadata ve UA satır sayıları eşleşmiyor!")

if len(metadata) != raw_afm.shape[0]:
    raise ValueError("Metadata ve AFM satır sayıları eşleşmiyor!")

if "sequence_id" not in metadata.columns:
    raise ValueError("sequence_id sütunu bulunamadı!")

if metadata["sequence_id"].isna().any():
    raise ValueError("sequence_id içerisinde eksik değer var!")

if metadata["sequence_id"].duplicated().any():
    raise ValueError("sequence_id değerleri benzersiz değil!")

if not (
    raw_fhr.shape == fhr.shape
    and raw_ua.shape == ua.shape
):
    raise ValueError("Ham ve işlenmiş sinyal boyutları eşleşmiyor!")

if raw_afm.ndim != 2:
    raise ValueError("AFM sinyali iki boyutlu olmalıdır!")

if raw_afm.shape[1] != fhr.shape[1]:
    raise ValueError("AFM ve FHR örnek uzunlukları eşleşmiyor!")

print("Veri setleri yüklendi.")
print("Segment sayısı:", len(metadata))


# --------------------------------------------------
# 4. TEMEL İSTATİSTİKLER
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
# 5. ARDIŞIK ÖRNEK FARKLARI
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
# 6. UA SABİT BÖLGE ANALİZİ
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
# 7. AFM KALİTE ÖZELLİKLERİ
# --------------------------------------------------

def calculate_afm_quality_features(signal):

    values = signal[np.isfinite(signal)]
    valid_count = len(values)

    if valid_count == 0:
        return {
            "afm_missing_ratio": 1.0,
            "afm_valid_count": 0,
            "afm_std": np.nan,
            "afm_unique_count": 0,
            "afm_is_constant": np.nan,
        }

    return {
        "afm_missing_ratio": np.mean(
            ~np.isfinite(signal)
        ),
        "afm_valid_count": valid_count,
        "afm_std": np.std(values),
        "afm_unique_count": len(np.unique(values)),
        "afm_is_constant": int(
            len(np.unique(values)) == 1
        ),
    }


# --------------------------------------------------
# 8. FHR-UA KANAL İLİŞKİLERİ
# --------------------------------------------------

def calculate_fhr_ua_relationship(fhr_signal, ua_signal):

    valid_mask = (
        np.isfinite(fhr_signal)
        & np.isfinite(ua_signal)
    )

    valid_fhr = fhr_signal[valid_mask]
    valid_ua = ua_signal[valid_mask]

    valid_pair_count = len(valid_fhr)

    if valid_pair_count < 2:
        correlation = np.nan

    elif np.std(valid_fhr) == 0 or np.std(valid_ua) == 0:
        correlation = np.nan

    else:
        correlation = np.corrcoef(
            valid_fhr,
            valid_ua
        )[0, 1]

    return {
        "fhr_ua_valid_pair_count": valid_pair_count,
        "fhr_ua_correlation": correlation,
    }
# --------------------------------------------------
# 8.1 FHR BASELINE AND VARIABILITY FEATURES
# --------------------------------------------------

def calculate_fhr_variability_features(signal, outlier_mask):

    clean_signal = signal.astype(float).copy()

    # Şüpheli ölçümleri yeni hesaplamaların dışında bırak
    clean_signal[outlier_mask] = np.nan

    valid_values = clean_signal[
        np.isfinite(clean_signal)
    ]

    result = {
        "fhr_baseline_estimate": np.nan,
        "fhr_stv_proxy": np.nan,
        "fhr_ltv_proxy": np.nan,
        "fhr_low_variability_ratio": np.nan,
        "fhr_variability_valid_window_count": 0
    }

    if len(valid_values) < 120:
        return result

    # Segment düzeyinde yaklaşık baseline
    result["fhr_baseline_estimate"] = float(
        np.median(valid_values)
    )

    # STV proxy: ardışık geçerli örnek farkları
    valid_pairs = (
        np.isfinite(clean_signal[:-1])
        & np.isfinite(clean_signal[1:])
    )

    differences = np.abs(
        np.diff(clean_signal)[valid_pairs]
    )

    if len(differences) > 0:

        result["fhr_stv_proxy"] = float(
            np.mean(differences)
        )

    # 60 saniyelik değişkenlik pencereleri
    window_size = 60

    window_ranges = []

    for start in range(
        0,
        len(clean_signal) - window_size + 1,
        window_size
    ):

        window = clean_signal[
            start:start + window_size
        ]

        valid_window = window[
            np.isfinite(window)
        ]

        # Pencerenin en az %80'i geçerli olmalı
        if len(valid_window) < 48:
            continue

        q05, q95 = np.percentile(
            valid_window,
            [5, 95]
        )

        window_ranges.append(q95 - q05)

    result["fhr_variability_valid_window_count"] = len(
        window_ranges
    )

    if len(window_ranges) > 0:

        window_ranges = np.asarray(window_ranges)

        # LTV proxy
        result["fhr_ltv_proxy"] = float(
            np.mean(window_ranges)
        )

        # Düşük değişkenlik adayı pencere oranı
        result["fhr_low_variability_ratio"] = float(
            np.mean(window_ranges < 5)
        )

    return result

# --------------------------------------------------
# 8.2 FHR EVENT CANDIDATE FEATURES
# --------------------------------------------------


# --------------------------------------------------
# 8.3 FHR TACHYCARDIA AND BRADYCARDIA PROXIES
# --------------------------------------------------








# --------------------------------------------------
# 8.4 UA CONTRACTION CANDIDATE FEATURES
# --------------------------------------------------


# --------------------------------------------------
# 9. HER SEGMENT İÇİN ÖZELLİK ÇIKAR
# --------------------------------------------------

feature_rows = []

for i in range(fhr.shape[0]):

    row = {
        "sequence_id": metadata.iloc[i]["sequence_id"]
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
                (valid_fhr >= 110)
                & (valid_fhr <= 160)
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

    # FHR baseline ve değişkenlik: 5 yeni özellik

    row.update(
        calculate_fhr_variability_features(
            fhr[i],
            masks["fhr_processed_outliers"][i]
        )
    )

    # FHR event candidates: 12 özellik
    # Scenario A: original event detection


    row.update(
        calculate_fhr_event_features(
            fhr[i],
            masks["fhr_processed_outliers"][i]
        )
    )

    # FHR rate proxies: 8 yeni özellik

    row.update(
        calculate_fhr_rate_features(
            fhr[i],
            masks["fhr_processed_outliers"][i]
        )
    )

    # UA contraction candidates: 9 yeni özellik

    row.update(
        calculate_ua_candidate_features(
            raw_ua[i]
        )
    )


    # UA istatistikleri: 8 özellik

    ua_statistics = calculate_statistics(ua[i], "ua")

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
        ~np.isfinite(raw_ua[i])
        & np.isfinite(ua[i])
    )

    # AFM kalite özellikleri: 5 özellik

    row.update(
        calculate_afm_quality_features(raw_afm[i])
    )



    # --------------------------------------------------
    # DOCTOR DISAGREEMENT FEATURES: 5 özellik
    # --------------------------------------------------

    doctor1 = metadata.iloc[i]["doctor1"]
    doctor2 = metadata.iloc[i]["doctor2"]
    doctor3 = metadata.iloc[i]["doctor3"]

    doctor_scores = np.array(
        [doctor1, doctor2, doctor3],
        dtype=float
    )

    row.update({

        "doctor_score_range": (
            np.max(doctor_scores) - np.min(doctor_scores)
        ),

        "doctor_score_std": np.std(doctor_scores),

        "doctor1_doctor2_diff": abs(doctor1 - doctor2),

        "doctor1_doctor3_diff": abs(doctor1 - doctor3),

        "doctor2_doctor3_diff": abs(doctor2 - doctor3),

    })
    # FHR-UA kanal ilişkileri: 2 özellik



    row.update(
        calculate_fhr_ua_relationship(fhr[i], ua[i])
    )

    row.update(
        calculate_additional_features(
            raw_fhr[i],
            raw_ua[i],
            raw_afm[i],
            fhr[i],
            masks["fhr_processed_outliers"][i]
        )
    )

    feature_rows.append(row)



# --------------------------------------------------
# 10. CSV OLARAK KAYDET
# --------------------------------------------------

features_df = pd.DataFrame(feature_rows)

# --------------------------------------------------
# DOCTOR FEATURES: AYRI DOSYAYA KAYDET
# --------------------------------------------------

doctor_columns = [
    "doctor_score_range",
    "doctor_score_std",
    "doctor1_doctor2_diff",
    "doctor1_doctor3_diff",
    "doctor2_doctor3_diff"
]

# Doktor özelliklerini ayrı DataFrame'e al
doctor_features_df = features_df[
    ["sequence_id"] + doctor_columns
].copy()

# Doktor özelliklerini sinyal tablosundan çıkar
features_df = features_df.drop(
    columns=doctor_columns
)

# --------------------------------------------------
# ID VALIDATION
# --------------------------------------------------

expected_ids = metadata["sequence_id"].reset_index(drop=True)

if not features_df["sequence_id"].reset_index(drop=True).equals(expected_ids):
    raise ValueError("Sinyal özellikleri ve metadata ID'leri eşleşmiyor!")

if not doctor_features_df["sequence_id"].reset_index(drop=True).equals(expected_ids):
    raise ValueError("Doktor özellikleri ve metadata ID'leri eşleşmiyor!")

if features_df["sequence_id"].duplicated().any():
    raise ValueError("Sinyal CSV dosyasında yinelenen sequence_id var!")

if doctor_features_df["sequence_id"].duplicated().any():
    raise ValueError("Doktor CSV dosyasında yinelenen sequence_id var!")

# --------------------------------------------------
# SAVE CSV FILES
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

DOCTOR_OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "doctor_disagreement_features.csv"
)

DOCTOR_OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

features_df.to_csv(
    OUTPUT_PATH,
    index=False
)

doctor_features_df.to_csv(
    DOCTOR_OUTPUT_PATH,
    index=False
)

print("\nSinyal özellikleri kaydedildi:")
print(OUTPUT_PATH)

print("\nDoktor özellikleri kaydedildi:")
print(DOCTOR_OUTPUT_PATH)

print("\nSinyal özellikleri boyutu:", features_df.shape)
print("Doktor özellikleri boyutu:", doctor_features_df.shape)
# --------------------------------------------------
# DOCTOR DISAGREEMENT ANALYSIS
# --------------------------------------------------

print("\n--- DOCTOR DISAGREEMENT ANALYSIS ---")

disagreement_columns = [
    "doctor_score_range",
    "doctor_score_std",
    "doctor1_doctor2_diff",
    "doctor1_doctor3_diff",
    "doctor2_doctor3_diff"
]

print("\nAnlaşmazlık özelliklerinin istatistikleri:")

print(
    doctor_features_df[disagreement_columns].describe()
)

print("\nEn yüksek anlaşmazlığa sahip ilk 10 kayıt:")

print(
    doctor_features_df[
        ["sequence_id"] + disagreement_columns
    ]
    .sort_values(
        by="doctor_score_range",
        ascending=False
    )
    .head(10)
)
# --------------------------------------------------
# DOCTOR PAIRWISE COMPARISON
# --------------------------------------------------

print("\n--- DOCTOR PAIRWISE COMPARISON ---")

pair_columns = [
    "doctor1_doctor2_diff",
    "doctor1_doctor3_diff",
    "doctor2_doctor3_diff"
]

print("\nDoktor çiftlerinin fark ortalamaları:")

print(doctor_features_df[pair_columns].mean())

print("\nDoktorların sıralaması:")

doctor_order = pd.DataFrame({
    "doctor1": metadata["doctor1"],
    "doctor2": metadata["doctor2"],
    "doctor3": metadata["doctor3"]
})

print(
    "Doctor 1 her zaman en düşük:",
    (
        (doctor_order["doctor1"] < doctor_order["doctor2"]) &
        (doctor_order["doctor1"] < doctor_order["doctor3"])
    ).sum()
)

print(
    "Doctor 2 her zaman en düşük:",
    (
        (doctor_order["doctor2"] < doctor_order["doctor1"]) &
        (doctor_order["doctor2"] < doctor_order["doctor3"])
    ).sum()
)

print(
    "Doctor 3 her zaman en yüksek:",
    (
        (doctor_order["doctor3"] > doctor_order["doctor1"]) &
        (doctor_order["doctor3"] > doctor_order["doctor2"])
    ).sum()
)
# --------------------------------------------------
# 11. SONUÇLARI KONTROL ET
# --------------------------------------------------

print("\n--- FEATURE EXTRACTION RESULTS ---")

print("Segment sayısı:", len(features_df))

print(
    "Öznitelik sayısı:",
    len(features_df.columns) - 1
)

print("\nCSV shape:", features_df.shape)

print("Kaydedilen dosya:", OUTPUT_PATH)

print("\nİlk 5 satır:")
print(features_df.head())

print("\nEksik özellik değerleri:")
print(features_df.isna().sum())


# --------------------------------------------------
# 12. AFM QUALITY SUMMARY
# --------------------------------------------------

print("\n--- AFM QUALITY SUMMARY ---")

print(
    "AFM missing ratio ortalaması:",
    features_df["afm_missing_ratio"].mean()
)

print(
    "AFM valid count ortalaması:",
    features_df["afm_valid_count"].mean()
)

print(
    "AFM std ortalaması:",
    features_df["afm_std"].mean()
)

print("\nAFM unique count dağılımı:")

print(
    features_df["afm_unique_count"].value_counts()
)

print(
    "AFM constant segment sayısı:",
    features_df["afm_is_constant"].sum()
)


# --------------------------------------------------
# 13. TAMAMEN EKSİK UA SEGMENTLERİ
# --------------------------------------------------

all_missing_ua = []

for i in range(raw_ua.shape[0]):

    if not np.any(np.isfinite(raw_ua[i])):
        all_missing_ua.append(i)

print("\n--- ALL-MISSING UA SEGMENTS ---")

print("Segment indeksleri:", all_missing_ua)
print("Toplam:", len(all_missing_ua))


# --------------------------------------------------
# 14. UA SIGNAL INSPECTION
# --------------------------------------------------
# Bu bölüm yeni feature üretmez.
# UA sinyalinin yapısını inceler ve kasılma özellikleri
# çıkarılmasının uygun olup olmadığını değerlendirmemizi sağlar.

ua_valid_counts = []
ua_unique_counts = []
ua_std_values = []
ua_ranges = []

for i in range(raw_ua.shape[0]):

    valid_values = raw_ua[i][
        np.isfinite(raw_ua[i])
    ]

    ua_valid_counts.append(len(valid_values))

    ua_unique_counts.append(
        len(np.unique(valid_values))
    )

    if len(valid_values) > 0:

        ua_std_values.append(
            float(np.std(valid_values))
        )

        ua_ranges.append(
            float(
                np.max(valid_values)
                - np.min(valid_values)
            )
        )

    else:

        ua_std_values.append(np.nan)
        ua_ranges.append(np.nan)


ua_valid_counts = np.asarray(ua_valid_counts)

ua_unique_counts = np.asarray(ua_unique_counts)

ua_std_values = np.asarray(
    ua_std_values,
    dtype=float
)

ua_ranges = np.asarray(
    ua_ranges,
    dtype=float
)


print("\n--- UA SIGNAL INSPECTION ---")

print("Toplam segment:", len(raw_ua))

print(
    "Örnek başına sinyal uzunluğu:",
    raw_ua.shape[1]
)

print(
    "Tamamen eksik segment:",
    int(np.sum(ua_valid_counts == 0))
)

print(
    "Tek farklı geçerli değere sahip segment:",
    int(
        np.sum(
            (ua_valid_counts > 0)
            & (ua_unique_counts == 1)
        )
    )
)

print(
    "Birden fazla farklı değere sahip segment:",
    int(np.sum(ua_unique_counts > 1))
)

print(
    "Ortalama geçerli örnek sayısı:",
    float(np.mean(ua_valid_counts))
)

print(
    "Medyan geçerli örnek sayısı:",
    float(np.median(ua_valid_counts))
)

print(
    "Ortalama standart sapma:",
    float(np.nanmean(ua_std_values))
)

print(
    "Medyan standart sapma:",
    float(np.nanmedian(ua_std_values))
)

print(
    "Ortalama sinyal aralığı:",
    float(np.nanmean(ua_ranges))
)


# --------------------------------------------------
# 15. UA UNIQUE VALUE COUNT DAĞILIMI
# --------------------------------------------------

print("\nUA unique value count dağılımı:")

unique_values, unique_frequencies = np.unique(
    ua_unique_counts,
    return_counts=True
)

for value, frequency in zip(
    unique_values,
    unique_frequencies
):

    print(
        f"  {int(value)} farklı değer: "
        f"{int(frequency)} segment"
    )


# --------------------------------------------------
# 16. UA STANDART SAPMA VE ARALIK ÖZETİ
# --------------------------------------------------

print("\nUA standart sapma özeti:")

print(
    pd.Series(ua_std_values).describe()
)

print("\nUA sinyal aralığı özeti:")

print(
    pd.Series(ua_ranges).describe()
)


# --------------------------------------------------
# 17. DEĞİŞKEN UA SİNYALLERİNDEN ÖRNEKLER
# --------------------------------------------------

variable_ua_indices = np.where(
    ua_unique_counts > 1
)[0][:10]

print(
    "\nBirden fazla farklı UA değeri bulunan "
    "ilk 10 segment:"
)

if len(variable_ua_indices) == 0:

    print("Bulunamadı.")

else:

    for index in variable_ua_indices:

        print(
            f"  sequence_id="
            f"{metadata.iloc[index]['sequence_id']}, "
            f"valid_count={ua_valid_counts[index]}, "
            f"unique_count={ua_unique_counts[index]}, "
            f"std={ua_std_values[index]:.4f}, "
            f"range={ua_ranges[index]:.4f}"
        )


print("\nUA signal inspection tamamlandı.")


# --------------------------------------------------
# 18. UA SIGNAL VISUAL INSPECTION
# --------------------------------------------------



# Grafiklerin kaydedileceği klasör
UA_PLOT_DIR = BASE_DIR / "reports" / "ua_inspection"
UA_PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Tamamen eksik veya sabit olmayan, değişken sinyalleri seç
valid_indices = np.where(
    (ua_valid_counts > 0)
    & (ua_unique_counts > 1)
)[0]

if len(valid_indices) == 0:
    print("Grafik oluşturmak için değişken UA sinyali bulunamadı.")

else:
    # Standart sapmaya göre sırala
    sorted_indices = valid_indices[
        np.argsort(ua_std_values[valid_indices])
    ]

    # Farklı değişkenlik seviyelerinden en fazla 6 segment seç
    positions = np.linspace(
        0,
        len(sorted_indices) - 1,
        min(6, len(sorted_indices))
    ).astype(int)

    selected_indices = sorted_indices[positions]

    print("\n--- SELECTED UA SIGNALS ---")

    for plot_number, index in enumerate(selected_indices, start=1):

        raw_signal = raw_ua[index]
        processed_signal = ua[index]

        sequence_id = metadata.iloc[index]["sequence_id"]

        x = np.arange(len(raw_signal))

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(14, 8),
            sharex=True
        )

        # Ham UA sinyali
        axes[0].plot(
            x,
            raw_signal,
            linewidth=0.8
        )

        axes[0].set_title(
            f"Raw UA Signal - sequence_id: {sequence_id}"
        )
        axes[0].set_ylabel("UA value")
        axes[0].grid(alpha=0.3)

        # İşlenmiş UA sinyali
        axes[1].plot(
            x,
            processed_signal,
            linewidth=0.8
        )

        axes[1].set_title("Processed UA Signal")
        axes[1].set_xlabel("Sample index")
        axes[1].set_ylabel("UA value")
        axes[1].grid(alpha=0.3)

        fig.suptitle(
            f"UA Signal Inspection - Segment {plot_number}",
            fontsize=14
        )

        plt.tight_layout()

        output_file = (
            UA_PLOT_DIR
            / f"ua_segment_{sequence_id}.png"
        )

        plt.savefig(
            output_file,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            f"Grafik kaydedildi: {output_file} "
            f"| sequence_id={sequence_id} "
            f"| std={ua_std_values[index]:.3f}"
        )

    print("\nUA grafik incelemesi tamamlandı.")
    print("Grafik klasörü:", UA_PLOT_DIR)



# --------------------------------------------------
# 19. UA CONTRACTION CANDIDATE DETECTION
# --------------------------------------------------



CANDIDATE_DIR = BASE_DIR / "reports" / "ua_contraction_candidates"
CANDIDATE_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 20. SELECTED SEGMENTS
# --------------------------------------------------

valid_indices = np.where(
    (ua_valid_counts > 0)
    & (ua_unique_counts > 1)
)[0]

if len(valid_indices) == 0:

    print("Analiz edilecek UA sinyali bulunamadı.")

else:

    sorted_indices = valid_indices[
        np.argsort(ua_std_values[valid_indices])
    ]

    positions = np.linspace(
        0,
        len(sorted_indices) - 1,
        min(6, len(sorted_indices))
    ).astype(int)

    selected_indices = sorted_indices[positions]

    candidate_summary = []

    for index in selected_indices:

        raw_signal = raw_ua[index]

        result = detect_ua_candidates(raw_signal)

        smoothed = result["smoothed"]
        baseline = result["baseline"]

        peaks = result["candidate_indices"]
        prominences = result["candidate_prominences"]

        sequence_id = metadata.iloc[index]["sequence_id"]

        x = np.arange(len(raw_signal))

        fig, ax = plt.subplots(
            figsize=(15, 6)
        )

        # Ham sinyal
        ax.plot(
            x,
            raw_signal,
            color="gray",
            alpha=0.45,
            linewidth=0.8,
            label="Raw UA"
        )

        # Yumuşatılmış sinyal
        ax.plot(
            x,
            smoothed,
            linewidth=1.2,
            label="Smoothed UA"
        )

        # Yerel başlangıç seviyesi
        ax.plot(
            x,
            baseline,
            linestyle="--",
            linewidth=1,
            label="Estimated baseline"
        )

        # Aday tepe noktaları
        if len(peaks) > 0:

            ax.scatter(
                peaks,
                smoothed[peaks],
                marker="x",
                s=70,
                label="Candidate peaks"
            )

        ax.set_title(
            f"UA Candidate Inspection - sequence_id: {sequence_id}"
        )

        ax.set_xlabel("Sample index")
        ax.set_ylabel("UA value")

        ax.grid(alpha=0.3)
        ax.legend()

        output_file = (
            CANDIDATE_DIR
            / f"ua_candidates_{sequence_id}.png"
        )

        plt.tight_layout()
        plt.savefig(
            output_file,
            dpi=150,
            bbox_inches="tight"
        )
        plt.close(fig)

        candidate_summary.append({
            "sequence_id": sequence_id,
            "candidate_peak_count": len(peaks),
            "candidate_prominence_mean": (
                float(np.mean(prominences))
                if len(prominences) > 0
                else np.nan
            )
        })

        print(
            f"sequence_id={sequence_id} | "
            f"Aday tepe sayısı={len(peaks)}"
        )

    candidate_df = pd.DataFrame(candidate_summary)

    candidate_df.to_csv(
        CANDIDATE_DIR / "candidate_summary.csv",
        index=False
    )

    print("\n--- UA CANDIDATE DETECTION SUMMARY ---")
    print(candidate_df.to_string(index=False))

    print("\nGrafikler:", CANDIDATE_DIR)


# --------------------------------------------------
# 21. CHECK CONTRACTION ANNOTATIONS
# --------------------------------------------------

print("\n--- METADATA COLUMNS ---")

for column in metadata.columns:
    print(column)

keywords = [
    "contract",
    "contraction",
    "uter",
    "event",
    "annotation",
    "label",
    "uc"
]

possible_columns = [
    column
    for column in metadata.columns
    if any(
        keyword in column.lower()
        for keyword in keywords
    )
]

print("\n--- POSSIBLE CONTRACTION ANNOTATION COLUMNS ---")

if possible_columns:

    for column in possible_columns:
        print(f"\nColumn: {column}")
        print(metadata[column].value_counts(dropna=False).head(20))

else:
    print("Kontraksiyon etiketi olabilecek sütun bulunamadı.")



# --------------------------------------------------
# 22. FULL DATASET UA EVENT CANDIDATE ANALYSIS
# --------------------------------------------------

full_dataset_results = []

for index in range(len(raw_ua)):

    signal = raw_ua[index]

    result = detect_ua_candidates(signal)

    peaks = result["candidate_indices"]
    prominences = result["candidate_prominences"]
    widths = result["candidate_widths"]

    valid_values = signal[np.isfinite(signal)]

    valid_count = len(valid_values)

    missing_ratio = 1 - (valid_count / len(signal))

    unique_count = len(np.unique(valid_values))

    saturation_ratio = (
        np.mean(valid_values >= 99.5)
        if valid_count > 0
        else np.nan
    )

    full_dataset_results.append({
        "sequence_id": metadata.iloc[index]["sequence_id"],
        "ua_missing_ratio": missing_ratio,
        "ua_unique_count": unique_count,
        "ua_saturation_ratio": saturation_ratio,
        "ua_candidate_count": (
            len(peaks)
            if any(
                end - start >= 15
                for start, end in get_valid_runs(signal)
            )
            else np.nan
        ),
        "ua_mean_candidate_prominence": (
            float(np.mean(prominences))
            if len(prominences) > 0
            else np.nan
        ),
        "ua_mean_candidate_width_samples": (
            float(np.mean(widths))
            if len(widths) > 0
            else np.nan
        )
    })


# Sonuçları DataFrame'e dönüştür
full_candidate_df = pd.DataFrame(full_dataset_results)

# Kaydet
FULL_RESULTS_DIR = (
    BASE_DIR / "reports" / "ua_full_dataset_analysis"
)

FULL_RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

full_candidate_df.to_csv(
    FULL_RESULTS_DIR / "ua_event_candidate_analysis.csv",
    index=False
)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n--- FULL DATASET UA EVENT CANDIDATE SUMMARY ---")

print("Toplam segment:", len(full_candidate_df))

print(
    "Aday bulunan segment:",
    (full_candidate_df["ua_candidate_count"] > 0).sum()
)

print(
    "Aday bulunmayan segment:",
    (full_candidate_df["ua_candidate_count"] == 0).sum()
)

print(
    "Degerlendirilemeyen segment:",
    full_candidate_df["ua_candidate_count"].isna().sum()
)

print(
    "\nAday sayısı istatistikleri:"
)

print(
    full_candidate_df["ua_candidate_count"].describe()
)

print(
    "\nAday sayısı dağılımı:"
)

print(
    full_candidate_df["ua_candidate_count"]
    .value_counts()
    .sort_index()
)

print(
    "\nEksik veri oranı özeti:"
)

print(
    full_candidate_df["ua_missing_ratio"].describe()
)

print(
    "\nDoygunluk oranı özeti:"
)

print(
    full_candidate_df["ua_saturation_ratio"].describe()
)

print(
    "\nSonuç dosyası:",
    FULL_RESULTS_DIR / "ua_event_candidate_analysis.csv"
)



# --------------------------------------------------
# 23. UA CANDIDATE COUNT vs SIGNAL QUALITY
# --------------------------------------------------

quality_rows = []

for index, signal in enumerate(raw_ua):

    valid = signal[np.isfinite(signal)]

    if len(valid) == 0:
        signal_std = np.nan
        signal_range = np.nan
    else:
        signal_std = float(np.std(valid))
        signal_range = float(np.max(valid) - np.min(valid))

    quality_rows.append({
        "sequence_id": metadata.iloc[index]["sequence_id"],
        "ua_std": signal_std,
        "ua_range": signal_range,
        "ua_valid_count": len(valid)
    })

quality_df = pd.DataFrame(quality_rows)

analysis_df = full_candidate_df.merge(
    quality_df,
    on="sequence_id",
    how="left"
)

# Spearman ilişkileri
print("\n--- CANDIDATE COUNT vs SIGNAL QUALITY ---")

for column in [
    "ua_std",
    "ua_range",
    "ua_missing_ratio",
    "ua_saturation_ratio"
]:

    subset = analysis_df[
        ["ua_candidate_count", column]
    ].dropna()

    if len(subset) > 2:
        rho, p_value = spearmanr(
            subset["ua_candidate_count"],
            subset[column]
        )

        print(
            f"{column}: "
            f"Spearman rho={rho:.4f}, "
            f"p-value={p_value:.6g}"
        )


# Standart sapmaya göre dört grup
analysis_df["ua_variability_group"] = pd.qcut(
    analysis_df["ua_std"],
    q=4,
    labels=[
        "Low",
        "Medium-Low",
        "Medium-High",
        "High"
    ],
    duplicates="drop"
)

print("\n--- CANDIDATES BY UA VARIABILITY ---")

print(
    analysis_df.groupby(
        "ua_variability_group",
        observed=True
    )["ua_candidate_count"].agg(
        ["count", "mean", "median", "max"]
    )
)


# Sonuçları kaydet
analysis_df.to_csv(
    FULL_RESULTS_DIR / "ua_candidate_quality_analysis.csv",
    index=False
)

print(
    "\nKalite analizi kaydedildi:",
    FULL_RESULTS_DIR / "ua_candidate_quality_analysis.csv"
)


# ============================================================
# UA CANDIDATE DETECTION - VARIABILITY GROUP VISUALIZATION
# ============================================================


# Her segmentin UA standart sapmasını hesapla
ua_std_values = np.array([
    np.nanstd(segment) if np.isfinite(segment).any() else np.nan
    for segment in raw_ua
])

# Tamamen eksik segmentleri çıkar
valid_indices = np.where(np.isfinite(ua_std_values))[0]

# Standart sapmaya göre dört gruba ayır
std_ranks = pd.Series(ua_std_values[valid_indices]).rank(
    method="first"
)

groups = pd.qcut(
    std_ranks,
    q=4,
    labels=["Low", "Medium-Low", "Medium-High", "High"]
)

group_indices = {
    name: valid_indices[np.asarray(groups == name)]
    for name in ["Low", "Medium-Low", "Medium-High", "High"]
}

# Grafik klasörü
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

output_dir = os.path.join(
    PROJECT_ROOT,
    "reports",
    "ua_full_dataset_analysis",
    "variability_plots"
)
os.makedirs(output_dir, exist_ok=True)

# Her gruptan rastgele 5 segment seç
rng = np.random.default_rng(42)

selected_segments = {}

for group_name, indices in group_indices.items():

    sample_size = min(5, len(indices))

    selected = rng.choice(
        indices,
        size=sample_size,
        replace=False
    )

    selected_segments[group_name] = selected

    print(
        f"{group_name}: "
        f"{len(indices)} segment, "
        f"{sample_size} örnek seçildi."
    )

# 4 grup x 5 grafik
fig, axes = plt.subplots(
    4, 5,
    figsize=(22, 15)
)

for row, (group_name, indices) in enumerate(selected_segments.items()):

    for col, idx in enumerate(indices):

        ax = axes[row, col]

        signal = raw_ua[idx]

        result = detect_ua_candidates(signal)

        x = np.arange(len(signal))

        # Ham sinyal
        ax.plot(
            x,
            signal,
            label="Raw UA",
            alpha=0.45
        )

        # Yumuşatılmış sinyal
        ax.plot(
            x,
            result["smoothed"],
            label="Smoothed UA",
            linewidth=1.5
        )

        # Baseline
        ax.plot(
            x,
            result["baseline"],
            label="Baseline",
            linestyle="--"
        )

        # Aday tepeler
        candidate_indices = result["candidate_indices"]

        if len(candidate_indices) > 0:

            ax.scatter(
                candidate_indices,
                result["smoothed"][candidate_indices],
                marker="x",
                s=45,
                label="Candidate peaks"
            )

        ax.set_title(
            f"{group_name} | Segment {idx + 1}\n"
            f"Std={ua_std_values[idx]:.2f} | "
            f"Candidates={len(candidate_indices)}"
        )

        ax.set_xlabel("Sample")
        ax.set_ylabel("UA")
        ax.grid(alpha=0.2)

        if row == 0 and col == 0:
            ax.legend(fontsize=8)

plt.suptitle(
    "UA Candidate Detection Across Variability Groups",
    fontsize=16
)

plt.tight_layout()

output_path = os.path.join(
    output_dir,
    "ua_variability_group_comparison.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nGrafik kaydedildi:", os.path.abspath(output_path))

print("\n--- UA GROUP CANDIDATE SUMMARY ---")

for group_name, indices in selected_segments.items():

    candidate_counts = []

    for idx in indices:
        result = detect_ua_candidates(raw_ua[idx])

        candidate_counts.append(
            len(result["candidate_indices"])
        )

    print(
        f"{group_name}: "
        f"Candidate counts = {candidate_counts}, "
        f"Mean = {np.mean(candidate_counts):.2f}"
    )


print("\n--- METADATA DISAGREEMENT COLUMNS ---")

print("Metadata columns:")
print(metadata.columns.tolist())

print("\nDoctor ratings:")
print(metadata[
    ["doctor1", "doctor2", "doctor3", "doctoravg"]
].describe())

print("\nFirst 10 rows:")
print(metadata[
    ["sequence_id", "doctor1", "doctor2", "doctor3", "doctoravg"]
].head(10))

print("\n--- DOCTOR RATINGS INSPECTION ---")

doctor_columns = ["doctor1", "doctor2", "doctor3", "doctoravg"]

print("\nVeri tipleri:")
print(metadata[doctor_columns].dtypes)

print("\nİstatistiksel özet:")
print(metadata[doctor_columns].describe())

print("\nİlk 20 kayıt:")
print(metadata[
    ["sequence_id", "doctor1", "doctor2", "doctor3", "doctoravg"]
].head(20))

print("\nDoktor puanlarının farklı değerleri:")
for column in doctor_columns:
    print(f"\n{column}:")
    print(metadata[column].value_counts(dropna=False).sort_index())


print("\n--- DOCTOR RATINGS INSPECTION ---")

doctor_columns = ["doctor1", "doctor2", "doctor3", "doctoravg"]

print("\nVeri tipleri:")
print(metadata[doctor_columns].dtypes)

print("\nİstatistiksel özet:")
print(metadata[doctor_columns].describe())

print("\nİlk 20 kayıt:")
print(metadata[
    ["sequence_id", "doctor1", "doctor2", "doctor3", "doctoravg"]
].head(20))

for column in doctor_columns:
    print(f"\n{column} değer dağılımı:")
    print(metadata[column].value_counts(dropna=False).sort_index())


# --------------------------------------------------
# SIGNAL FEATURES vs DOCTOR DISAGREEMENT
# --------------------------------------------------


print("\n--- SIGNAL FEATURES vs DOCTOR DISAGREEMENT ---")

# Doctor disagreement target
target = doctor_features_df["doctor_score_range"]

# Only signal features are used.
# sequence_id is excluded because it is an identifier.
signal_columns = [
    col for col in features_df.columns
    if col != "sequence_id"
]

results = []

for column in signal_columns:

    valid_data = features_df[[column]].copy()
    valid_data["disagreement"] = target

    valid_data = valid_data.dropna()

    if (
        len(valid_data) < 3
        or valid_data[column].nunique() < 2
    ):
        continue

    rho, p_value = spearmanr(
        valid_data[column],
        valid_data["disagreement"]
    )

    results.append({
        "feature": column,
        "spearman_rho": rho,
        "p_value": p_value,
        "sample_count": len(valid_data)
    })

results_df = pd.DataFrame(results)

# Multiple testing correction
if not results_df.empty:

    results_df["adjusted_p_value"] = multipletests(
        results_df["p_value"],
        method="fdr_bh"
    )[1]

    results_df["abs_rho"] = (
        results_df["spearman_rho"].abs()
    )

    results_df = results_df.sort_values(
        by="abs_rho",
        ascending=False
    )

    print("\nEn güçlü 15 ilişki:")

    print(
        results_df[
            [
                "feature",
                "spearman_rho",
                "p_value",
                "adjusted_p_value",
                "sample_count"
            ]
        ].head(15).to_string(index=False)
    )

    output_path = (
            BASE_DIR
            / "reports"
            / "doctor_disagreement_signal_correlations.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(output_path, index=False)

    results_df.to_csv(output_path, index=False)

    print("\nSonuç dosyası:", output_path)

else:
    print("Analiz için yeterli özellik bulunamadı.")


print("\n--- SOURCE GROUP INSPECTION ---")

print("Toplam segment:", len(metadata))

print(
    "Farklı kaynak kayıt grubu:",
    metadata["source_record_group"].nunique()
)

print("\nGrup başına segment sayısı:")

print(
    metadata["source_record_group"]
    .value_counts()
    .describe()
)

print("\nEn fazla segmente sahip ilk 10 grup:")

print(
    metadata["source_record_group"]
    .value_counts()
    .head(10)
)

print("\n--- SOURCE GROUP SPLIT LEAKAGE CHECK ---")

group_split_counts = (
    metadata.groupby("source_record_group")["benchmark_split"]
    .nunique()
)

print("\nBirden fazla split içerisinde bulunan kaynak grup sayısı:")
print((group_split_counts > 1).sum())

print("\nKaynak gruplarının split dağılımı:")
print(metadata.groupby("benchmark_split")["source_record_group"].nunique())

print("\nBirden fazla split'e dağılan ilk 20 grup:")
leaking_groups = group_split_counts[group_split_counts > 1]

print(leaking_groups.head(20))


print("\n--- DETAILED GROUP SPLIT ANALYSIS ---")

print("\nSegment sayıları:")
print(metadata["benchmark_split"].value_counts())

print("\nKaynak grup başına split dağılımı:")

group_split_table = pd.crosstab(
    metadata["source_record_group"],
    metadata["benchmark_split"]
)

print(group_split_table.head(15))

print("\nSplit kombinasyonları:")

group_split_patterns = (
    metadata.groupby("source_record_group")["benchmark_split"]
    .apply(lambda x: "+".join(sorted(set(x))))
)

print(group_split_patterns.value_counts())

print("\nBirden fazla split'e dağılan toplam grup:")
print((group_split_table.gt(0).sum(axis=1) > 1).sum())

print("\n--- SOURCE GROUP SIZE DISTRIBUTION ---")

group_sizes = metadata.groupby("source_record_group").size()

print("\nGrup büyüklükleri:")
print(group_sizes.describe())

print("\nBirden fazla segmente sahip grup sayısı:")
print((group_sizes > 1).sum())

print("\nEn büyük 15 grup:")
print(group_sizes.sort_values(ascending=False).head(15))
