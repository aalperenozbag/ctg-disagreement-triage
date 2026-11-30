
from pathlib import Path
import pandas as pd
import ast

BASE_DIR = Path(__file__).resolve().parent.parent

FILE_PATH = BASE_DIR / "data" / "raw" / "CTG_dataset_Zenodo_revised.xlsx"

print("Dosya yolu:", FILE_PATH)
print("Dosya bulundu mu?:", FILE_PATH.exists())

df = pd.read_excel(FILE_PATH)

print("\nVERİ SETİ BİLGİLERİ")
print("-------------------")
print("Veri boyutu:", df.shape)
print("Sütunlar:", df.columns.tolist())

signal_columns = ["fhr", "ua", "afm"]

for column in signal_columns:
    df[column] = df[column].apply(
        lambda x: ast.literal_eval(x)
        if isinstance(x, str) else x
    )

print("\nSİNYAL UZUNLUKLARI")
print("-------------------")

for column in signal_columns:
    lengths = df[column].apply(len)
    print(f"\n{column.upper()}:")
    print(lengths.value_counts())

print("\nKAYIT KONTROLÜ")
print("-------------------")
print("Toplam segment:", len(df))
print("Benzersiz segment:", df["sequence_id"].nunique())
print("Kaynak grup:", df["source_record_group"].nunique())

print("\nVeri okuma işlemi tamamlandı!")


signal_columns = ["fhr", "ua", "afm"]

for column in signal_columns:
    print(f"\n{column.upper()} KONTROLÜ")

    lengths = df[column].apply(
        lambda x: len(ast.literal_eval(x))
        if isinstance(x, str) else len(x)
    )

    print("Örnek uzunlukları:")
    print(lengths.value_counts())

    print("Eksik hücre sayısı:", df[column].isna().sum())


print("\n1. HAFTA VERİ DOĞRULAMA RAPORU")
print("=" * 40)

print("Toplam segment:", len(df))
print("Benzersiz segment:", df["sequence_id"].nunique())
print("Kaynak grup:", df["source_record_group"].nunique())

for column in ["fhr", "ua", "afm"]:
    lengths = df[column].apply(
        lambda x: len(ast.literal_eval(x))
        if isinstance(x, str) else len(x)
    )

    print(f"\n{column.upper()}")
    print("Örnek uzunluğu dağılımı:")
    print(lengths.value_counts().to_dict())
    print("Tamamı 1024 mü?:", (lengths == 1024).all())

print("\nBenchmark dağılımı:")
print(df["benchmark_split"].value_counts())

print("\nVeri doğrulama tamamlandı.")
