
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from event_detection import (
    calculate_fhr_event_features,
    detect_ua_candidates
)


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR = BASE_DIR / "reports" / "event_quality"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

with open(DATA_DIR / "firat_ctg.pkl", "rb") as f:
    raw_data = pickle.load(f)

with open(
    DATA_DIR / "firat_ctg_preprocessed.pkl", "rb"
) as f:
    processed_data = pickle.load(f)

metadata = raw_data["metadata"]

fhr = processed_data["signals"]["fhr"]
raw_ua = raw_data["signals"]["ua"]

masks = processed_data["masks"]

assert np.array_equal(
    metadata["sequence_id"].to_numpy(),
    processed_data["metadata"]["sequence_id"].to_numpy()
)

print("Total segments:", len(metadata))


# --------------------------------------------------
# 3. EVENT QUALITY ANALYSIS
# --------------------------------------------------

fhr_rows = []
ua_rows = []

for i in range(len(metadata)):

    sequence_id = int(metadata.iloc[i]["sequence_id"])

    _, events = calculate_fhr_event_features(
        fhr[i],
        masks["fhr_processed_outliers"][i],
        return_events=True
    )

    # FHR event quality

    for event_type in ["fhr_acc", "fhr_dec"]:

        for event in events[event_type]:

            start = event["start"]
            end = event["end"]

            interpolation_mask = masks[
                "fhr_interpolated"
            ][i, start:end]

            jump_mask = masks[
                "fhr_jumps_gt25"
            ][i, start:end]

            fhr_rows.append({

                "sequence_id": sequence_id,

                "event_type": event_type,

                "start_sample": start,

                "end_sample": end,

                "duration_s": event["duration_s"],

                "amplitude": event["amplitude"],

                "area": event["area"],

                "interpolated_count": int(
                    interpolation_mask.sum()
                ),

                "interpolated_ratio": float(
                    interpolation_mask.mean()
                ),

                "raw_jump_count": int(
                    jump_mask.sum()
                ),

                "contains_interpolation": bool(
                    interpolation_mask.any()
                ),

                "contains_raw_jump": bool(
                    jump_mask.any()
                )
            })

    # UA candidate quality

    detection = detect_ua_candidates(raw_ua[i])

    peaks = detection["candidate_indices"]

    prominences = detection["candidate_prominences"]

    widths = detection["candidate_widths"]

    for peak, prominence, width in zip(
        peaks, prominences, widths
    ):

        ua_rows.append({

            "sequence_id": sequence_id,

            "peak_sample": int(peak),

            "prominence": float(prominence),

            "width_s": float(width),

            "peak_in_constant_region": bool(
                masks["ua_constant_ge10s"][i, peak]
            ),

            "segment_missing_ratio": float(
                np.isnan(raw_ua[i]).mean()
            )
        })

    if (i + 1) % 500 == 0:

        print(
            f"Processed {i + 1}/{len(metadata)} segments"
        )


# --------------------------------------------------
# 4. SAVE EVENT-LEVEL REPORTS
# --------------------------------------------------

fhr_df = pd.DataFrame(fhr_rows)

ua_df = pd.DataFrame(ua_rows)

fhr_df.to_csv(
    OUTPUT_DIR / "fhr_event_quality.csv",
    index=False
)

ua_df.to_csv(
    OUTPUT_DIR / "ua_candidate_quality.csv",
    index=False
)


# --------------------------------------------------
# 5. FHR QUALITY SUMMARY
# --------------------------------------------------

print("\n--- FHR EVENT QUALITY SUMMARY ---")

fhr_summary = []

for event_type, group in fhr_df.groupby("event_type"):

    print("\nEvent type:", event_type)

    print("Total events:", len(group))

    print(
        "Events containing interpolation:",
        group["contains_interpolation"].sum()
    )

    print(
        "Interpolation affected (%):",
        round(
            group["contains_interpolation"].mean() * 100,
            2
        )
    )

    print(
        "Events containing raw jumps:",
        group["contains_raw_jump"].sum()
    )

    print(
        "Raw jump affected (%):",
        round(
            group["contains_raw_jump"].mean() * 100,
            2
        )
    )

    for threshold in [0.10, 0.20, 0.30, 0.50]:

        affected = (
            group["interpolated_ratio"] > threshold
        )

        count = int(affected.sum())

        percentage = float(affected.mean() * 100)

        print(
            f"Interpolation ratio > {threshold:.0%}: "
            f"{count} events ({percentage:.2f}%)"
        )

        fhr_summary.append({

            "event_type": event_type,

            "interpolation_threshold": threshold,

            "total_events": len(group),

            "affected_events": count,

            "affected_percentage": percentage
        })


pd.DataFrame(fhr_summary).to_csv(
    OUTPUT_DIR / "fhr_interpolation_sensitivity.csv",
    index=False
)


# --------------------------------------------------
# 6. UA WIDTH SENSITIVITY ANALYSIS
# --------------------------------------------------

print("\n--- UA CANDIDATE QUALITY SUMMARY ---")

print("Total UA candidates:", len(ua_df))

print("\nWidth statistics:")

print(ua_df["width_s"].describe())

print(
    "\nPeaks in constant regions:",
    ua_df["peak_in_constant_region"].sum()
)

print(
    "Peaks in constant regions (%):",
    round(
        ua_df["peak_in_constant_region"].mean() * 100,
        2
    )
)

ua_summary = []

for threshold in [60, 90, 120, 180, 240, 300]:

    affected = ua_df["width_s"] > threshold

    removed = int(affected.sum())

    remaining = len(ua_df) - removed

    percentage = float(affected.mean() * 100)

    print(
        f"Width > {threshold}s: "
        f"{removed} candidates ({percentage:.2f}%) | "
        f"Remaining: {remaining}"
    )

    ua_summary.append({

        "maximum_width_s": threshold,

        "total_candidates": len(ua_df),

        "excluded_candidates": removed,

        "remaining_candidates": remaining,

        "excluded_percentage": percentage
    })


pd.DataFrame(ua_summary).to_csv(
    OUTPUT_DIR / "ua_width_sensitivity.csv",
    index=False
)


# --------------------------------------------------
# 7. EXTREME CASES
# --------------------------------------------------

print("\n--- TOP 10 DECELERATION AMPLITUDES ---")

print(
    fhr_df[
        fhr_df["event_type"] == "fhr_dec"
    ].nlargest(10, "amplitude")[
        [
            "sequence_id",
            "duration_s",
            "amplitude",
            "interpolated_ratio",
            "raw_jump_count"
        ]
    ].to_string(index=False)
)

print("\n--- TOP 10 UA CANDIDATE WIDTHS ---")

print(
    ua_df.nlargest(10, "width_s")[
        [
            "sequence_id",
            "peak_sample",
            "width_s",
            "prominence",
            "peak_in_constant_region"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# 8. COMPLETION
# --------------------------------------------------

print("\n--- EVENT QUALITY ANALYSIS COMPLETED ---")

print("FHR event rows:", len(fhr_df))

print("UA candidate rows:", len(ua_df))

print("Output directory:", OUTPUT_DIR)

print("Original features.csv was not modified.")
