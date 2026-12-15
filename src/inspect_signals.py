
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


for channel in ["fhr", "ua"]:

    signals = df[channel].apply(parse_signal)
    all_values = np.concatenate(signals.to_list())

    valid_values = all_values[~np.isnan(all_values)]

    print("\n" + "=" * 50)
    print(f"{channel.upper()} DEĞER İNCELEMESİ")
    print("=" * 50)

    print("Toplam örnek:", len(all_values))
    print("NaN sayısı:", np.isnan(all_values).sum())
    print("Sıfır sayısı:", np.sum(all_values == 0))
    print("255 sayısı:", np.sum(all_values == 255))

    print("En küçük değer:", np.min(valid_values))
    print("En büyük değer:", np.max(valid_values))

    print("Benzersiz değer sayısı:", len(np.unique(valid_values)))
    print("İlk 20 benzersiz değer:", np.unique(valid_values)[:20])
