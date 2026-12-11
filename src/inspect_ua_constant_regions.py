
from pathlib import Path
import pickle
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"

with open(DATA_PATH, "rb") as file:
    data = pickle.load(file)

ua = data["signals"]["ua"]

print("UA veri şekli:", ua.shape)


def find_constant_runs(signal):
    """NaN değerleri sınır kabul ederek ardışık eşit değerleri bulur."""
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

    return runs


all_runs = []
segment_longest_runs = []

for segment in ua:
    runs = find_constant_runs(segment)
    all_runs.extend(runs)

    segment_longest_runs.append(max(runs) if runs else 0)

all_runs = np.array(all_runs)
segment_longest_runs = np.array(segment_longest_runs)

print("\n--- UA SABİT BÖLGE ANALİZİ ---")
print("Toplam sabit bölge:", len(all_runs))

for threshold in [10, 30, 60]:
    count = np.sum(all_runs >= threshold)
    print(f"{threshold} saniye ve üzeri sabit bölge: {count}")

print("\n--- SÜRE İSTATİSTİKLERİ ---")
print("En uzun sabit bölge:", np.max(all_runs), "saniye")
print("Ortalama sabit bölge:", round(np.mean(all_runs), 2), "saniye")
print("Medyan sabit bölge:", np.median(all_runs), "saniye")

print("\n--- SEGMENT BAZLI ANALİZ ---")
print("İncelenen segment:", len(segment_longest_runs))
print("En az 30 saniye sabit kalan segment:",
      np.sum(segment_longest_runs >= 30))
print("En az 60 saniye sabit kalan segment:",
      np.sum(segment_longest_runs >= 60))

print("\nUA sabit bölge analizi tamamlandı.")
