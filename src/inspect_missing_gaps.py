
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


def get_missing_runs(signal):
    missing = np.isnan(signal)

    padded = np.concatenate(([False], missing, [False]))
    changes = np.diff(padded.astype(int))

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return ends - starts


for channel in ["fhr", "ua"]:

    print("ŞU AN İNCELENEN KANAL:", channel)

    all_runs = []

    for value in df[channel]:
        signal = parse_signal(value)
        runs = get_missing_runs(signal)
        all_runs.extend(runs.tolist())

    runs = np.array(all_runs)

    print("\n" + "=" * 45)
    print(channel.upper(), "EKSİK ARALIK ANALİZİ")
    print("=" * 45)

    print("Toplam eksik aralık:", len(runs))
    print("1-14 saniye:", np.sum((runs >= 1) & (runs < 15)))
    print("15 saniye ve üzeri:", np.sum(runs >= 15))
    print("En uzun eksik aralık:", np.max(runs) if len(runs) else 0)

    if len(runs):
        print("Ortalama eksik aralık:", np.mean(runs))
        print("Medyan eksik aralık:", np.median(runs))
