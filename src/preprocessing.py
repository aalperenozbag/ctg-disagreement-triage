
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

    processed = np.array([
        interpolate_short_gaps(segment, max_gap=14)
        for segment in original
    ])

    processed_signals[channel] = processed

    print(f"\n--- {channel.upper()} PREPROCESSING ---")
    print("Orijinal NaN:", np.isnan(original).sum())
    print("İşlem sonrası NaN:", np.isnan(processed).sum())

    print(
        "Doldurulan örnek:",
        np.isnan(original).sum() - np.isnan(processed).sum()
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
    np.isnan(original_fhr) &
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
    "fhr_raw_outliers": raw_fhr_outlier_mask,
    "fhr_interpolated": interpolated_mask,
    "fhr_interpolated_outliers": interpolated_outlier_mask,
    "fhr_processed_outliers": processed_fhr_outlier_mask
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
        "method": "linear interpolation",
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

print("\nPreprocessing işlemi tamamlandı.")
