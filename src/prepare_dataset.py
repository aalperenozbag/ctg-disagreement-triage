
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
import ast

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXCEL_PATH = PROJECT_ROOT / "data" / "raw" / "CTG_dataset_Zenodo_revised.xlsx"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "firat_ctg.pkl"


def parse_signal(value):
    """Excel hücresindeki sinyal metnini NumPy dizisine dönüştürür."""

    if isinstance(value, str):
        value = ast.literal_eval(value)

    if value is None:
        return np.full(1024, np.nan)

    return np.asarray(value, dtype=float)


# Excel dosyasını oku
df = pd.read_excel(EXCEL_PATH)

signal_columns = ["fhr", "ua", "afm"]

signals = {}

for column in signal_columns:
    arrays = df[column].apply(parse_signal).to_list()

    # Her segmentin 1024 örnek içerdiğini kontrol et
    lengths = [len(array) for array in arrays]

    if not all(length == 1024 for length in lengths):
        raise ValueError(f"{column} sütununda 1024 örnek içermeyen segmentler var.")

    signals[column] = np.stack(arrays)

metadata = df.drop(columns=signal_columns).copy()

# Çıktı klasörünü oluştur
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

dataset = {
    "signals": signals,
    "metadata": metadata
}

with open(OUTPUT_PATH, "wb") as file:
    pickle.dump(dataset, file)

print("\nDataset başarıyla oluşturuldu!")
print("Segment sayısı:", len(df))

for column in signal_columns:
    print(f"{column.upper()} şekli:", signals[column].shape)
    print(f"{column.upper()} eksik değer sayısı:", np.isnan(signals[column]).sum())

print("Source group sayısı:", metadata["source_record_group"].nunique())
print("Kaydedilen dosya:", OUTPUT_PATH)
