
from pathlib import Path
import pandas as pd
import ast
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "data" / "raw" / "CTG_dataset_Zenodo_revised.xlsx"

df = pd.read_excel(INPUT_PATH)


def parse_signal(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)

    return np.array(
        [np.nan if x is None else float(x) for x in value],
        dtype=float
    )


total_jumps = 0
total_valid_pairs = 0
segment_jump_counts = []

for signal in df["fhr"]:

    values = parse_signal(signal)

    # Ardışık iki örneğin de geçerli olması gerekir.
    valid_pairs = (
        ~np.isnan(values[:-1]) &
        ~np.isnan(values[1:])
    )

    differences = np.abs(np.diff(values))

    jumps = valid_pairs & (differences > 25)

    total_jumps += np.sum(jumps)
    total_valid_pairs += np.sum(valid_pairs)

    segment_jump_counts.append(np.sum(jumps))


print("FHR ZAMAN SIRALI SIÇRAMA ANALİZİ")
print("=" * 45)

print("Toplam segment:", len(df))
print("Geçerli ardışık çift:", total_valid_pairs)
print("25 bpm üzeri sıçrama:", total_jumps)
print("Sıçrama bulunan segment:",
      sum(count > 0 for count in segment_jump_counts))
print("En fazla sıçrama bulunan segment:",
      max(segment_jump_counts))
print("Segment başına ortalama sıçrama:",
      np.mean(segment_jump_counts))
