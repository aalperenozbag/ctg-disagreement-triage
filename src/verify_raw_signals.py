import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from load_data import (
    EXCEL_PATH,
    OUTPUT_PATH,
    SIGNAL_COLUMNS,
    EXPECTED_LENGTH,
    load_dataset,
    prepare_signals,
    prepare_metadata,
)

from prepare_modeling_dataset import (
    verify_input_hashes,
    load_modeling_inputs,
)

print("\n--- RAW SIGNAL VERIFICATION ---")

verify_input_hashes()

# 1. Orijinal Excel'i oku

df = load_dataset()

excel_signals = prepare_signals(df)
excel_metadata = prepare_metadata(df)

# 2. Mevcut PKL dosyasini oku

with open(OUTPUT_PATH, "rb") as file:
    dataset = pickle.load(file)

pkl_signals = dataset["signals"]
pkl_metadata = dataset["metadata"]

# 3. Metadata kontrolu

assert len(excel_metadata) == 3701
assert len(pkl_metadata) == 3701

assert pkl_metadata["sequence_id"].is_unique

assert (
    pkl_metadata["source_record_group"].nunique()
    == 1357
)

pd.testing.assert_frame_equal(
    excel_metadata.reset_index(drop=True),
    pkl_metadata.reset_index(drop=True),
)

print("\nMetadata equality: PASS")
print("Sequence IDs: PASS")
print("Source groups: PASS")
print("Segment order: PASS")

# 4. Sinyalleri birebir karsilastir

channel_results = {}

for channel in SIGNAL_COLUMNS:

    original = excel_signals[channel]
    saved = pkl_signals[channel]

    assert original.shape == (3701, EXPECTED_LENGTH)
    assert saved.shape == original.shape

    same_missing = np.array_equal(
        np.isnan(original),
        np.isnan(saved),
    )

    same_values = np.array_equal(
        original,
        saved,
        equal_nan=True,
    )

    assert same_missing, f"{channel}: Missing mask mismatch"
    assert same_values, f"{channel}: Signal value mismatch"
    assert not np.isinf(saved).any()

    channel_results[channel] = {
        "shape": list(saved.shape),
        "missing_count": int(np.isnan(saved).sum()),
        "missing_mask_equal": bool(same_missing),
        "values_equal": bool(same_values),
    }

    print(f"\n{channel.upper()}")
    print("Shape:", saved.shape)
    print("Missing count:", np.isnan(saved).sum())
    print("Missing mask equality: PASS")
    print("Signal value equality: PASS")
    print("Infinite values: 0")

# 5. Resmi model girdileriyle eslestir

X, y, folds = load_modeling_inputs()

ids = set(pkl_metadata["sequence_id"])

assert ids == set(X.index)
assert ids == set(y.index)
assert ids == set(folds["sequence_id"])

expected_groups = pkl_metadata.set_index(
    "sequence_id"
)["source_record_group"]

actual_groups = folds["sequence_id"].map(
    expected_groups
)

assert actual_groups.eq(
    folds["source_record_group"]
).all()

print("\nFeature IDs: PASS")
print("Target IDs: PASS")
print("Fold IDs: PASS")
print("Fold source groups: PASS")

# 6. Dogrulama raporunu kaydet

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


report = {
    "segments": 3701,
    "source_groups": 1357,
    "samples_per_channel": EXPECTED_LENGTH,
    "metadata_equal": True,
    "official_ids_equal": True,
    "official_groups_equal": True,
    "channels": channel_results,
    "excel_sha256": sha256_file(EXCEL_PATH),
    "pkl_sha256": sha256_file(OUTPUT_PATH),
    "verification": "PASS",
}

output = Path("reports/model_pilots")
output.mkdir(parents=True, exist_ok=True)

report_path = output / "raw_signal_verification.json"

report_path.write_text(
    json.dumps(report, indent=2)
)

print("\nSaved:", report_path)
print("Original Excel modified: NO")
print("Original PKL modified: NO")
print("Model training performed: NO")
print("\nRAW SIGNAL VERIFICATION: PASS")
