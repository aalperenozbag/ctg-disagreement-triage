
from pathlib import Path
import ast
import pickle

import numpy as np
import pandas as pd


# --------------------------------------------------
# DOSYA YOLLARI
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXCEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "CTG_dataset_Zenodo_revised.xlsx"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "firat_ctg.pkl"
)

SIGNAL_COLUMNS = ["fhr", "ua", "afm"]
EXPECTED_LENGTH = 1024


# --------------------------------------------------
# SİNYAL OKUMA VE DÖNÜŞTÜRME
# --------------------------------------------------

def parse_signal(value):
    """Excel hücresindeki sinyali NumPy dizisine dönüştürür."""

    if value is None:
        return np.full(EXPECTED_LENGTH, np.nan)

    if isinstance(value, str):
        value = ast.literal_eval(value)

    if np.isscalar(value) and pd.isna(value):
        return np.full(EXPECTED_LENGTH, np.nan)

    return np.asarray(value, dtype=float)


# --------------------------------------------------
# VERİ SETİNİ YÜKLEME
# --------------------------------------------------

def load_dataset():

    print("Dosya yolu:", EXCEL_PATH)
    print("Dosya bulundu mu?:", EXCEL_PATH.exists())

    if not EXCEL_PATH.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {EXCEL_PATH}"
        )

    df = pd.read_excel(EXCEL_PATH)

    required_columns = SIGNAL_COLUMNS + [
        "sequence_id",
        "source_record_group",
        "benchmark_split"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Eksik sütunlar: {missing_columns}"
        )

    print("\nVERİ SETİ BİLGİLERİ")
    print("-------------------")
    print("Veri boyutu:", df.shape)
    print("Sütunlar:", df.columns.tolist())

    return df


# --------------------------------------------------
# VERİ DOĞRULAMA VE SİNYAL HAZIRLAMA
# --------------------------------------------------

def prepare_signals(df):

    signals = {}

    print("\nSİNYAL DOĞRULAMA RAPORU")
    print("=" * 40)

    for column in SIGNAL_COLUMNS:

        arrays = df[column].apply(parse_signal).to_list()

        lengths = [len(array) for array in arrays]

        print(f"\n{column.upper()}")
        print("Örnek uzunluğu dağılımı:")
        print(pd.Series(lengths).value_counts().to_dict())

        if not all(length == EXPECTED_LENGTH for length in lengths):
            raise ValueError(
                f"{column} sütununda 1024 örnek içermeyen segmentler var."
            )

        signals[column] = np.stack(arrays)

        print("Sinyal şekli:", signals[column].shape)
        print(
            "Eksik değer sayısı:",
            np.isnan(signals[column]).sum()
        )

    return signals


# --------------------------------------------------
# METADATA HAZIRLAMA
# --------------------------------------------------

def prepare_metadata(df):

    metadata = df.drop(columns=SIGNAL_COLUMNS).copy()

    print("\nKAYIT KONTROLÜ")
    print("-------------------")
    print("Toplam segment:", len(df))
    print("Benzersiz segment:", df["sequence_id"].nunique())
    print(
        "Kaynak grup:",
        metadata["source_record_group"].nunique()
    )

    print("\nBenchmark dağılımı:")
    print(metadata["benchmark_split"].value_counts())

    return metadata


# --------------------------------------------------
# PKL DOSYASINI KAYDETME
# --------------------------------------------------

def save_dataset(signals, metadata):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = {
        "signals": signals,
        "metadata": metadata
    }

    with open(OUTPUT_PATH, "wb") as file:
        pickle.dump(dataset, file)

    print("\nDATASET BAŞARIYLA OLUŞTURULDU!")
    print("------------------------------")
    print("Segment sayısı:", len(metadata))
    print("Source group sayısı:", metadata["source_record_group"].nunique())
    print("Kaydedilen dosya:", OUTPUT_PATH)


# --------------------------------------------------
# ANA PROGRAM
# --------------------------------------------------

def main():

    df = load_dataset()

    signals = prepare_signals(df)

    metadata = prepare_metadata(df)

    save_dataset(signals, metadata)

    print("\nVeri okuma ve hazırlama tamamlandı!")


if __name__ == "__main__":
    main()
