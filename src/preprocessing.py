
from pathlib import Path
import pickle
import numpy as np


# --------------------------------------------------
# 1. DOSYA YOLLARI VE VERİ SETİNİ YÜKLEME
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "firat_ctg_preprocessed.pkl"

with open(INPUT_PATH, "rb") as file:
    data = pickle.load(file)

print("Veri seti başarıyla yüklendi.")

signals = data["signals"]

for channel in ["fhr", "ua", "afm"]:
    print(f"{channel.upper()} şekli:", signals[channel].shape)
    print(f"{channel.upper()} eksik değer:", np.isnan(signals[channel]).sum())



# --------------------------------------------------
# 1.1 HAM SİNYAL KALİTE MASKELERİ
# --------------------------------------------------

raw_fhr = signals["fhr"]
raw_ua = signals["ua"]
raw_afm = signals["afm"]

# Orijinal eksik değerler
fhr_missing_mask = np.isnan(raw_fhr)
ua_missing_mask = np.isnan(raw_ua)
afm_missing_mask = np.isnan(raw_afm)

# FHR sıfır ve fizyolojik aralık dışı adayları
fhr_zero_mask = raw_fhr == 0
fhr_below50_mask = raw_fhr < 50
fhr_above210_mask = raw_fhr > 210

# Ardışık geçerli FHR örnekleri
valid_fhr_pairs = (
    np.isfinite(raw_fhr[:, :-1]) &
    np.isfinite(raw_fhr[:, 1:])
)

# 25 bpm üzerindeki ani değişimler
fhr_jump_mask = np.zeros(
    raw_fhr.shape,
    dtype=bool
)

fhr_jump_mask[:, 1:] = (
    valid_fhr_pairs &
    (np.abs(np.diff(raw_fhr, axis=1)) > 25)
)

# Global FHR artifact mask
fhr_artifact_mask = (
    fhr_zero_mask |
    fhr_below50_mask |
    fhr_above210_mask |
    fhr_jump_mask
)

# UA ve AFM negatif değerleri
ua_negative_mask = raw_ua < 0
afm_negative_mask = raw_afm < 0

# UA ve AFM sabit bölgelerinin belirlenmesi

def calculate_constant_region_mask(signals, min_length=10):

    mask = np.zeros(signals.shape, dtype=bool)

    for i, signal in enumerate(signals):

        start = 0

        while start < len(signal):

            if not np.isfinite(signal[start]):
                start += 1
                continue

            end = start + 1

            while (
                end < len(signal)
                and np.isfinite(signal[end])
                and signal[end] == signal[start]
            ):
                end += 1

            if end - start >= min_length:
                mask[i, start:end] = True

            start = end

    return mask


ua_constant_mask = calculate_constant_region_mask(
    raw_ua,
    min_length=10
)

afm_constant_mask = calculate_constant_region_mask(
    raw_afm,
    min_length=10
)

print("\n--- RAW CONSTANT REGIONS ---")

print(
    "UA constant samples:",
    np.sum(ua_constant_mask)
)

print(
    "UA segments with constant regions:",
    np.any(ua_constant_mask, axis=1).sum()
)

print(
    "AFM constant samples:",
    np.sum(afm_constant_mask)
)

print(
    "AFM segments with constant regions:",
    np.any(afm_constant_mask, axis=1).sum()
)


print("\n--- RAW SIGNAL QUALITY ---")

print("FHR missing:", np.sum(fhr_missing_mask))
print("FHR zero:", np.sum(fhr_zero_mask))
print("FHR below 50:", np.sum(fhr_below50_mask))
print("FHR above 210:", np.sum(fhr_above210_mask))
print("FHR jumps > 25 bpm:", np.sum(fhr_jump_mask))

print("UA missing:", np.sum(ua_missing_mask))
print("UA negative:", np.sum(ua_negative_mask))

print("AFM missing:", np.sum(afm_missing_mask))
print("AFM negative:", np.sum(afm_negative_mask))




# --------------------------------------------------
# 2. KISA EKSİK ARALIKLARI INTERPOLASYONLA DOLDURMA
# --------------------------------------------------

def interpolate_short_gaps(signal, max_gap=14):
    """
    14 saniye veya daha kısa iç eksik aralıkları
    doğrusal interpolasyonla doldurur.

    Uzun, başlangıç ve bitiş eksik aralıklarını
    NaN olarak bırakır.
    """

    processed = signal.copy()

    missing = np.isnan(processed)

    padded = np.concatenate(([False], missing, [False]))
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    for start, end in zip(starts, ends):

        gap_length = end - start

        if gap_length <= max_gap:

            # Başlangıç ve bitiş boşluklarını doldurma
            if start == 0 or end == len(processed):
                continue

            left_value = processed[start - 1]
            right_value = processed[end]

            if not (
                np.isfinite(left_value)
                and np.isfinite(right_value)
            ):
                continue

            processed[start:end] = np.linspace(
                left_value,
                right_value,
                gap_length + 2
            )[1:-1]

    return processed


# --------------------------------------------------
# 3. FHR VE UA PREPROCESSING
# --------------------------------------------------

processed_signals = {}

for channel in ["fhr", "ua"]:

    original = signals[channel]

    cleaned = original.astype(float).copy()

    if channel == "fhr":
        cleaned[fhr_artifact_mask] = np.nan

    processed = np.array([
        interpolate_short_gaps(segment, max_gap=14)
        for segment in cleaned
    ])

    processed_signals[channel] = processed

    print(f"\n--- {channel.upper()} PREPROCESSING ---")
    print("Orijinal NaN:", np.isnan(original).sum())
    print("İşlem sonrası NaN:", np.isnan(processed).sum())

    print(
        "Doldurulan örnek:",
        np.sum(
            np.isnan(cleaned) &
            np.isfinite(processed)
        )
    )


# --------------------------------------------------
# 4. AFM KANALINI KORUMA
# --------------------------------------------------

processed_signals["afm"] = signals["afm"].copy()

print("\n--- AFM KANALI ---")
print("Orijinal NaN:", np.isnan(signals["afm"]).sum())
print("İşlem sonrası NaN:", np.isnan(processed_signals["afm"]).sum())


# Kanal boyutlarını kontrol et
for channel in ["fhr", "ua", "afm"]:
    print(
        f"{channel.upper()} son şekli:",
        processed_signals[channel].shape
    )


# --------------------------------------------------
# 5. KISA EKSİK ARALIK KONTROLÜ
# --------------------------------------------------

def count_short_missing_gaps(signal, max_gap=14):

    missing = np.isnan(signal)

    padded = np.concatenate(([False], missing, [False]))
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    count = 0

    for start, end in zip(starts, ends):

        gap_length = end - start

        if 1 <= gap_length <= max_gap:

            # Yalnızca iç aralıkları say
            if start != 0 and end != len(signal):
                count += 1

    return count


for channel in ["fhr", "ua"]:

    remaining_short_gaps = sum(
        count_short_missing_gaps(segment)
        for segment in processed_signals[channel]
    )

    print(
        f"{channel.upper()} kalan kısa iç eksik aralık:",
        remaining_short_gaps
    )


# --------------------------------------------------
# 6. FHR KALİTE MASKELERİ
# --------------------------------------------------

original_fhr = signals["fhr"]
processed_fhr = processed_signals["fhr"]

# İnterpolasyonla doldurulan örnekler
interpolated_mask = (
    (np.isnan(original_fhr) | fhr_artifact_mask) &
    np.isfinite(processed_fhr)
)

# Ham ölçümlerdeki şüpheli değerler
raw_fhr_outlier_mask = (
    (original_fhr < 50) |
    (original_fhr > 210)
)

# İnterpolasyonla oluşturulan şüpheli değerler
interpolated_outlier_mask = (
    interpolated_mask &
    (
        (processed_fhr < 50) |
        (processed_fhr > 210)
    )
)

# İşlenmiş verideki tüm şüpheli değerler
processed_fhr_outlier_mask = (
    (processed_fhr < 50) |
    (processed_fhr > 210)
)


print("\n--- FHR KALİTE KONTROLÜ ---")

print(
    "Ham veride şüpheli ölçüm:",
    np.sum(raw_fhr_outlier_mask)
)

print(
    "İnterpolasyonla üretilen şüpheli örnek:",
    np.sum(interpolated_outlier_mask)
)

print(
    "İşlenmiş veride toplam şüpheli örnek:",
    np.sum(processed_fhr_outlier_mask)
)


# --------------------------------------------------
# 7. MASKELERİN BOYUT KONTROLÜ
# --------------------------------------------------

masks = {
    # Mevcut maskeler
    "fhr_raw_outliers": raw_fhr_outlier_mask,
    "fhr_interpolated": interpolated_mask,
    "fhr_interpolated_outliers": interpolated_outlier_mask,
    "fhr_processed_outliers": processed_fhr_outlier_mask,

    # Yeni ham sinyal kalite maskeleri
    "fhr_missing": fhr_missing_mask,
    "ua_missing": ua_missing_mask,
    "afm_missing": afm_missing_mask,

    "fhr_zero": fhr_zero_mask,
    "fhr_below50": fhr_below50_mask,
    "fhr_above210": fhr_above210_mask,
    "fhr_jumps_gt25": fhr_jump_mask,

    "fhr_raw_artifacts": fhr_artifact_mask,

    "fhr_artifacts_interpolated": (
        fhr_artifact_mask & interpolated_mask
    ),

    "fhr_artifacts_remaining_nan": (
        fhr_artifact_mask & np.isnan(processed_fhr)
    ),

    "ua_negative": ua_negative_mask,
    "afm_negative": afm_negative_mask,

    "ua_constant_ge10s": ua_constant_mask,
    "afm_constant_ge10s": afm_constant_mask
}

print("\n--- MASKE BOYUTLARI ---")

for name, mask in masks.items():
    print(name, mask.shape)


# --------------------------------------------------
# 8. PREPROCESSED VERİ SETİNİ OLUŞTURMA
# --------------------------------------------------

processed_data = {
    "signals": processed_signals,
    "metadata": data["metadata"],
    "masks": masks,
    "preprocessing": {
        "method": "global FHR artifact cleaning followed by linear interpolation",
        "fhr_valid_range_bpm": [50, 210],
        "fhr_jump_threshold_bpm": 25,
        "fhr_jump_marking": "second sample of adjacent finite pair",
        "fhr_artifact_policy": "set to NaN before interpolation",
        "raw_signals_preserved": True,
        "max_gap_seconds": 14,
        "long_gaps": "kept as NaN",
        "leading_trailing_gaps": "kept as NaN",
        "afm": "preserved without interpolation",
        "sampling_frequency": "1 Hz"
    }
}


# --------------------------------------------------
# 9. VERİ SETİNİ KAYDETME
# --------------------------------------------------

with open(OUTPUT_PATH, "wb") as file:
    pickle.dump(processed_data, file)

print("\nPreprocessed dataset kaydedildi:")
print(OUTPUT_PATH)


# --------------------------------------------------
# 10. KAYDEDİLEN DOSYAYI TEKRAR YÜKLEME
# --------------------------------------------------

with open(OUTPUT_PATH, "rb") as file:
    saved_data = pickle.load(file)


print("\n--- KAYDEDİLEN VERİ SETİ KONTROLÜ ---")

for channel in ["fhr", "ua", "afm"]:

    signal = saved_data["signals"][channel]

    print(f"{channel.upper()} şekli:", signal.shape)
    print(f"{channel.upper()} NaN sayısı:", np.isnan(signal).sum())


print("Metadata mevcut:", "metadata" in saved_data)
print("Preprocessing bilgisi mevcut:", "preprocessing" in saved_data)
print("Maskeler mevcut:", "masks" in saved_data)


# --------------------------------------------------
# 11. KAYDEDİLEN MASKELERİ DOĞRULAMA
# --------------------------------------------------

print("\n--- KAYDEDİLEN MASKELER ---")

for name, mask in saved_data["masks"].items():

    print(name, mask.shape)

    assert mask.shape == (3701, 1024), (
        f"{name} maskesinin boyutu hatalı!"
    )


# --------------------------------------------------
# 12. SON KONTROLLER
# --------------------------------------------------

saved_fhr = saved_data["signals"]["fhr"]
saved_ua = saved_data["signals"]["ua"]

print("\n--- SON KONTROLLER ---")

print(
    "FHR 210 bpm üzeri:",
    np.sum(saved_fhr > 210)
)

print(
    "UA negatif değer:",
    np.sum(saved_ua < 0)
)

print(
    "FHR interpolasyon sayısı:",
    np.sum(saved_data["masks"]["fhr_interpolated"])
)

assert not np.isinf(saved_fhr).any()

assert not np.any(
    np.isfinite(saved_fhr) &
    ((saved_fhr < 50) | (saved_fhr > 210))
)

assert np.array_equal(
    saved_data["signals"]["afm"],
    raw_afm,
    equal_nan=True
)

for channel in ["fhr", "ua", "afm"]:
    assert saved_data["signals"][channel].shape == (3701, 1024)

print("\n--- GLOBAL FHR CLEANING ---")
print("Raw invalid samples:", raw_fhr_outlier_mask.sum())
print("Raw jump samples:", fhr_jump_mask.sum())
print("Total unique artifact samples:", fhr_artifact_mask.sum())
print("Artifacts interpolated:", masks["fhr_artifacts_interpolated"].sum())
print("Artifacts remaining NaN:", masks["fhr_artifacts_remaining_nan"].sum())
print("Processed FHR below 50:", np.sum(saved_fhr < 50))
print("Processed FHR above 210:", np.sum(saved_fhr > 210))
print("Processed FHR NaN:", np.isnan(saved_fhr).sum())
print("GLOBAL FHR CLEANING: PASS")

print("\nPreprocessing işlemi tamamlandı.")
