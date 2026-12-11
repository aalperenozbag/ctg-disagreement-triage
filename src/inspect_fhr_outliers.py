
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


all_fhr = np.concatenate(
    df["fhr"].apply(parse_signal).to_list()
)

valid_fhr = all_fhr[~np.isnan(all_fhr)]

print("FHR ŞÜPHELİ DEĞER İNCELEMESİ")
print("=" * 45)

print("50 altındaki değer:", np.sum(valid_fhr < 50))
print("210 üzerindeki değer:", np.sum(valid_fhr > 210))

print("50-110 arası:", np.sum((valid_fhr >= 50) & (valid_fhr < 110)))
print("110-160 arası:", np.sum((valid_fhr >= 110) & (valid_fhr <= 160)))
print("160 üzeri:", np.sum(valid_fhr > 160))

print("25 bpm üzeri ardışık fark sayısı:",
      np.sum(np.abs(np.diff(valid_fhr)) > 25))
