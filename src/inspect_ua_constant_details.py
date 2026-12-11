
from pathlib import Path
import pickle
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"

with open(DATA_PATH, "rb") as file:
    data = pickle.load(file)

ua = data["signals"]["ua"]

full_constant_segments = []
long_constant_runs = []


def get_constant_runs(signal, segment_index):
    runs = []
    start = 0

    while start < len(signal):
        value = signal[start]

        if not np.isfinite(value):
            start += 1
            continue

        end = start + 1

        while (
            end < len(signal)
            and np.isfinite(signal[end])
            and signal[end] == value
        ):
            end += 1

        length = end - start

        if length >= 30:
            runs.append({
                "segment": segment_index,
                "start": start,
                "end": end - 1,
                "length": length,
                "value": value
            })

        start = end

    return runs


for index, segment in enumerate(ua):
    valid = segment[np.isfinite(segment)]

    if (
        len(valid) == len(segment)
        and len(valid) > 0
        and np.all(valid == valid[0])
    ):
        full_constant_segments.append({
            "segment": index,
            "value": valid[0]
        })

    long_constant_runs.extend(
        get_constant_runs(segment, index)
    )


print("--- TAMAMEN SABİT UA SEGMENTLERİ ---")
print("Segment sayısı:", len(full_constant_segments))

for item in full_constant_segments[:20]:
    print(
        f"Segment {item['segment']}: "
        f"değer={item['value']}"
    )

print("\n--- EN UZUN 20 SABİT BÖLGE ---")

long_constant_runs.sort(
    key=lambda item: item["length"],
    reverse=True
)

for item in long_constant_runs[:20]:
    print(
        f"Segment={item['segment']}, "
        f"Başlangıç={item['start']}, "
        f"Bitiş={item['end']}, "
        f"Süre={item['length']} saniye, "
        f"Değer={item['value']}"
    )

print("\nAnaliz tamamlandı.")
