
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

metadata_path = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"
output_path = BASE_DIR / "data" / "processed" / "group_aware_splits.csv"

# --------------------------------------------------
# LOAD METADATA
# --------------------------------------------------

data = pd.read_pickle(metadata_path)
metadata = data["metadata"].copy()

print("Metadata shape:", metadata.shape)
print("Unique source groups:", metadata["source_record_group"].nunique())

# --------------------------------------------------
# GROUP-AWARE TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, temp_idx = next(
    split1.split(
        metadata,
        groups=metadata["source_record_group"]
    )
)

metadata["group_split"] = None
metadata.loc[metadata.index[train_idx], "group_split"] = "train"

temp = metadata.iloc[temp_idx]

split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_local, test_local = next(
    split2.split(
        temp,
        groups=temp["source_record_group"]
    )
)

metadata.loc[temp.index[val_local], "group_split"] = "validation"
metadata.loc[temp.index[test_local], "group_split"] = "test"

# --------------------------------------------------
# CHECK GROUP LEAKAGE
# --------------------------------------------------

check = metadata.groupby("source_record_group")["group_split"].nunique()

assert check.max() == 1, "Group leakage detected!"

# --------------------------------------------------
# SAVE SPLITS
# --------------------------------------------------

metadata[
    [
        "sequence_id",
        "source_record_group",
        "benchmark_split",
        "group_split"
    ]
].to_csv(output_path, index=False)

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("\nNew group-aware split:")
print(metadata["group_split"].value_counts())

print("\nGroup counts:")
print(
    metadata.groupby("group_split")["source_record_group"]
    .nunique()
)

print("\nGroup leakage:", (check > 1).sum())
print("\nSaved:", output_path)
