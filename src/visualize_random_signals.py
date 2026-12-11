
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_PATH = BASE_DIR / "data" / "processed" / "firat_ctg.pkl"

PREPROCESSED_PATH = (
    BASE_DIR / "data" / "processed" / "firat_ctg_preprocessed.pkl"
)

OUTPUT_DIR = BASE_DIR / "reports" / "random_signal_inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

with open(RAW_PATH, "rb") as file:
    raw_data = pickle.load(file)

with open(PREPROCESSED_PATH, "rb") as file:
    processed_data = pickle.load(file)

raw_signals = raw_data["signals"]
processed_signals = processed_data["signals"]

metadata = raw_data["metadata"]

print("Raw and preprocessed datasets loaded.")
print("Number of segments:", len(metadata))


# --------------------------------------------------
# 3. SELECT 10 RANDOM SEGMENTS
# --------------------------------------------------

RANDOM_SEED = 42
NUMBER_OF_SEGMENTS = 10

rng = np.random.default_rng(RANDOM_SEED)

selected_indices = np.sort(
    rng.choice(
        len(metadata),
        size=NUMBER_OF_SEGMENTS,
        replace=False
    )
)

selected_metadata = metadata.iloc[selected_indices].copy()

selected_metadata.insert(
    0,
    "segment_index",
    selected_indices
)

selected_metadata.to_csv(
    OUTPUT_DIR / "selected_segments.csv",
    index=False
)

print("\nSelected segment indices:")
print(selected_indices.tolist())


# --------------------------------------------------
# 4. GET INTERPOLATION MASKS
# --------------------------------------------------

masks = processed_data.get("masks", {})

fhr_interpolated_mask = masks.get("fhr_interpolated")

if fhr_interpolated_mask is None:
    fhr_interpolated_mask = (
        ~np.isfinite(raw_signals["fhr"])
        &
        np.isfinite(processed_signals["fhr"])
    )

ua_interpolated_mask = (
    ~np.isfinite(raw_signals["ua"])
    &
    np.isfinite(processed_signals["ua"])
)


# --------------------------------------------------
# 5. VISUALIZE EACH SEGMENT
# --------------------------------------------------

for segment_index in selected_indices:

    raw_fhr = np.asarray(
        raw_signals["fhr"][segment_index],
        dtype=float
    )

    processed_fhr = np.asarray(
        processed_signals["fhr"][segment_index],
        dtype=float
    )

    raw_ua = np.asarray(
        raw_signals["ua"][segment_index],
        dtype=float
    )

    processed_ua = np.asarray(
        processed_signals["ua"][segment_index],
        dtype=float
    )

    fhr_imputed = np.asarray(
        fhr_interpolated_mask[segment_index],
        dtype=bool
    )

    ua_imputed = np.asarray(
        ua_interpolated_mask[segment_index],
        dtype=bool
    )

    time = np.arange(len(raw_fhr))

    sequence_id = metadata.iloc[
        segment_index
    ]["sequence_id"]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(14, 8),
        sharex=True
    )

    # --------------------------------------------------
    # FHR
    # --------------------------------------------------

    axes[0].plot(
        time,
        raw_fhr,
        color="gray",
        linewidth=0.9,
        label="Raw FHR"
    )

    axes[0].plot(
        time,
        processed_fhr,
        color="blue",
        linewidth=1,
        alpha=0.8,
        label="Preprocessed FHR"
    )

    axes[0].scatter(
        time[fhr_imputed],
        processed_fhr[fhr_imputed],
        color="red",
        s=14,
        label="Interpolated points",
        zorder=3
    )

    axes[0].set_title(
        f"FHR - Segment {segment_index} "
        f"(Sequence ID: {sequence_id})"
    )

    axes[0].set_ylabel("FHR")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right")

    # --------------------------------------------------
    # UA
    # --------------------------------------------------

    axes[1].plot(
        time,
        raw_ua,
        color="gray",
        linewidth=0.9,
        label="Raw UA"
    )

    axes[1].plot(
        time,
        processed_ua,
        color="blue",
        linewidth=1,
        alpha=0.8,
        label="Preprocessed UA"
    )

    axes[1].scatter(
        time[ua_imputed],
        processed_ua[ua_imputed],
        color="red",
        s=14,
        label="Interpolated points",
        zorder=3
    )

    axes[1].set_title("UA")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("UA")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right")

    fig.suptitle(
        f"CTG Signal Quality Inspection - Segment {segment_index}",
        fontsize=14
    )

    fig.tight_layout()

    output_path = (
        OUTPUT_DIR / f"segment_{segment_index}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output_path.name)


# --------------------------------------------------
# 6. SUMMARY
# --------------------------------------------------

print("\nVisual inspection plots created successfully.")
print("Output directory:", OUTPUT_DIR)
print("Number of plots:", len(selected_indices))
