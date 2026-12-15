
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from event_detection import (
    calculate_fhr_event_features,
    calculate_fhr_rate_features,
    calculate_ua_candidate_features,
    detect_ua_candidates
)


# --------------------------------------------------
# 1. DOSYA YOLLARI
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR = BASE_DIR / "reports" / "event_validation"

EXTREME_DIR = OUTPUT_DIR / "extreme_cases"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EXTREME_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. VERİLERİ YÜKLE
# --------------------------------------------------

with open(DATA_DIR / "firat_ctg.pkl", "rb") as f:
    raw_data = pickle.load(f)

with open(
    DATA_DIR / "firat_ctg_preprocessed.pkl", "rb"
) as f:
    processed_data = pickle.load(f)

features = pd.read_csv(DATA_DIR / "features.csv")

raw_signals = raw_data["signals"]
signals = processed_data["signals"]
masks = processed_data["masks"]

metadata = raw_data["metadata"]

raw_fhr = raw_signals["fhr"]
raw_ua = raw_signals["ua"]
raw_afm = raw_signals["afm"]

fhr = signals["fhr"]
ua = signals["ua"]

assert metadata["sequence_id"].is_unique
assert features["sequence_id"].is_unique

assert np.array_equal(
    metadata["sequence_id"].to_numpy(),
    processed_data["metadata"]["sequence_id"].to_numpy()
)

assert np.array_equal(
    metadata["sequence_id"].to_numpy(),
    features["sequence_id"].to_numpy()
)

features_by_id = features.set_index("sequence_id")

id_to_index = {
    sequence_id: i
    for i, sequence_id in enumerate(metadata["sequence_id"])
}


# --------------------------------------------------
# 3. GRAFİK OLUŞTURMA FONKSİYONU
# --------------------------------------------------

def visualize_segment(sequence_id, output_dir, case_type):

    i = id_to_index[sequence_id]

    time = np.arange(len(fhr[i]))

    outlier_mask = masks["fhr_processed_outliers"][i]

    # Scenario A: original event detection

    clean_fhr = fhr[i].astype(float).copy()
    clean_fhr[outlier_mask] = np.nan

    fhr_features, events = calculate_fhr_event_features(
        fhr[i],
        outlier_mask,
        return_events=True
    )

    rate_features = calculate_fhr_rate_features(
        fhr[i],
        outlier_mask
    )

    ua_features = calculate_ua_candidate_features(
        raw_ua[i]
    )

    ua_detection = detect_ua_candidates(
        raw_ua[i]
    )

    baseline = events["baseline"]

    peaks = ua_detection["candidate_indices"]

    acc_events = events["fhr_acc"]
    dec_events = events["fhr_dec"]

    # CSV ile sayısal eşleşme kontrolü

    calculated_features = {
        **fhr_features,
        **rate_features,
        **ua_features
    }

    for name, value in calculated_features.items():

        expected = features_by_id.loc[sequence_id, name]

        assert np.isclose(
            value,
            expected,
            rtol=1e-10,
            atol=1e-10,
            equal_nan=True
        ), f"Mismatch: {sequence_id}, {name}"

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(17, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 2.5, 1.5]}
    )

    fig.suptitle(
        f"CTG Event Candidate Inspection | "
        f"Sequence ID: {sequence_id}",
        fontsize=16,
        fontweight="bold"
    )

    # ----------------------------------------------
    # PANEL 1: FHR
    # ----------------------------------------------

    ax = axes[0]

    ax.plot(
        time,
        raw_fhr[i],
        color="gray",
        alpha=0.5,
        linewidth=1,
        label="Raw FHR"
    )

    ax.plot(
        time,
        clean_fhr,
        color="royalblue",
        linewidth=1.2,
        label="Processed FHR (outliers excluded)"
    )

    if np.isfinite(baseline):

        ax.axhline(
            baseline,
            color="black",
            linestyle="--",
            label="Estimated baseline"
        )

        ax.axhline(
            baseline + 15,
            color="green",
            linestyle=":",
            alpha=0.7,
            label="Baseline + 15 bpm"
        )

        ax.axhline(
            baseline - 15,
            color="red",
            linestyle=":",
            alpha=0.7,
            label="Baseline - 15 bpm"
        )

    ax.axhline(
        160,
        color="darkorange",
        linestyle="--",
        alpha=0.7,
        label="Upper rate threshold (160 bpm)"
    )

    ax.axhline(
        110,
        color="purple",
        linestyle="--",
        alpha=0.7,
        label="Lower rate threshold (110 bpm)"
    )

    for j, event in enumerate(acc_events):

        ax.axvspan(
            event["start"] - 0.5,
            event["end"] - 0.5,
            color="green",
            alpha=0.18,
            label="Acceleration candidate" if j == 0 else None
        )

    for j, event in enumerate(dec_events):

        ax.axvspan(
            event["start"] - 0.5,
            event["end"] - 0.5,
            color="red",
            alpha=0.18,
            label="Deceleration candidate" if j == 0 else None
        )

    ax.scatter(
        time[outlier_mask],
        fhr[i][outlier_mask],
        color="darkred",
        marker="x",
        s=15,
        label="Flagged outliers"
    )

    ax.set_title(
        f"FHR | Acceleration candidates: {len(acc_events)} "
        f"| Deceleration candidates: {len(dec_events)}"
    )

    ax.set_ylabel("FHR (bpm)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.2)


    # ----------------------------------------------
    # PANEL 2: UA
    # ----------------------------------------------

    ax = axes[1]

    ax.plot(
        time,
        raw_ua[i],
        color="gray",
        alpha=0.6,
        label="Raw UA"
    )

    ax.plot(
        time,
        ua[i],
        color="steelblue",
        alpha=0.6,
        label="Processed UA"
    )

    ax.plot(
        time,
        ua_detection["smoothed"],
        color="darkorange",
        linewidth=1.5,
        label="Smoothed raw UA"
    )

    ax.plot(
        time,
        ua_detection["baseline"],
        color="black",
        linestyle="--",
        label="Local baseline"
    )

    ax.scatter(
        peaks,
        ua_detection["smoothed"][peaks],
        color="red",
        marker="o",
        s=45,
        zorder=5,
        label="Contraction candidate peak"
    )

    ua_count = ua_features["ua_candidate_count"]

    count_label = (
        "Not evaluable"
        if pd.isna(ua_count)
        else str(int(ua_count))
    )

    ax.set_title(
        f"UA | Contraction candidates: {count_label}"
    )

    ax.set_ylabel("UA (dataset units)")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(alpha=0.2)


    # ----------------------------------------------
    # PANEL 3: SIGNAL QUALITY
    # ----------------------------------------------

    ax = axes[2]

    quality_masks = [
        (
            "FHR missing",
            np.isnan(raw_fhr[i]),
            "red"
        ),
        (
            "FHR interpolated",
            masks["fhr_interpolated"][i],
            "royalblue"
        ),
        (
            "FHR outliers",
            outlier_mask,
            "darkorange"
        ),
        (
            "UA missing",
            np.isnan(raw_ua[i]),
            "red"
        ),
        (
            "UA interpolated",
            np.isnan(raw_ua[i]) & np.isfinite(ua[i]),
            "royalblue"
        ),
        (
            "AFM missing",
            np.isnan(raw_afm[i]),
            "gray"
        )
    ]

    for position, (label, mask, color) in enumerate(
        quality_masks
    ):

        ax.fill_between(
            time,
            position - 0.35,
            position + 0.35,
            where=mask,
            color=color,
            alpha=0.8,
            step="mid"
        )

    ax.set_yticks(range(len(quality_masks)))

    ax.set_yticklabels([
        item[0] for item in quality_masks
    ])

    ax.set_ylim(-0.5, len(quality_masks) - 0.5)
    ax.invert_yaxis()

    ax.set_title("Signal quality masks")
    ax.set_xlabel("Time (s, assuming 1 Hz)")
    ax.set_xlim(-0.5, len(time) - 0.5)
    ax.grid(axis="x", alpha=0.2)

    fig.text(
        0.5,
        0.01,
        "Exploratory algorithmic candidates — "
        "not clinically validated annotations.",
        ha="center",
        fontsize=10,
        color="dimgray"
    )

    plt.tight_layout(rect=[0, 0.035, 1, 0.95])

    output_path = output_dir / (
        f"{case_type}_sequence_{sequence_id}.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"Saved: {output_path.name} | "
        f"ACC={len(acc_events)} | "
        f"DEC={len(dec_events)} | "
        f"UA={count_label} | CSV match=PASS"
    )

    return {
        "sequence_id": sequence_id,
        "case_type": case_type,
        "baseline_estimate": baseline,
        **calculated_features,
        "fhr_missing_ratio": np.mean(
            np.isnan(raw_fhr[i])
        ),
        "ua_missing_ratio": np.mean(
            np.isnan(raw_ua[i])
        ),
        "afm_missing_ratio": np.mean(
            np.isnan(raw_afm[i])
        ),
        "csv_match": True,
        "figure": str(output_path.relative_to(BASE_DIR))
    }


# --------------------------------------------------
# 4. RASTGELE 10 SEGMENT
# --------------------------------------------------

rng = np.random.default_rng(42)

random_ids = rng.choice(
    metadata["sequence_id"].to_numpy(),
    size=10,
    replace=False
)

summary_rows = []

print("\n--- RANDOM EVENT INSPECTION ---")

for sequence_id in random_ids:

    summary_rows.append(
        visualize_segment(
            int(sequence_id),
            OUTPUT_DIR,
            "random"
        )
    )


# --------------------------------------------------
# 5. UÇ DEĞERLERİN İNCELENMESİ
# --------------------------------------------------

extreme_cases = {

    "maximum_deceleration_amplitude": int(
        features.loc[
            features["fhr_dec_max_amplitude"].idxmax(),
            "sequence_id"
        ]
    ),

    "maximum_ua_candidate_width": int(
        features.loc[
            features["ua_candidate_width_max_s"].idxmax(),
            "sequence_id"
        ]
    ),

    "maximum_ua_missing_ratio": int(
        features.loc[
            features["ua_missing_ratio"].idxmax(),
            "sequence_id"
        ]
    )
}

print("\n--- EXTREME CASE INSPECTION ---")

for case_type, sequence_id in extreme_cases.items():

    summary_rows.append(
        visualize_segment(
            sequence_id,
            EXTREME_DIR,
            case_type
        )
    )


# --------------------------------------------------
# 6. ÖZET RAPOR
# --------------------------------------------------

summary_df = pd.DataFrame(summary_rows)

summary_path = OUTPUT_DIR / "event_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n--- EVENT INSPECTION COMPLETED ---")

print("Random cases:", len(random_ids))
print("Extreme cases:", len(extreme_cases))
print("Total figures:", len(summary_df))
print("All CSV checks passed:", summary_df["csv_match"].all())
print("Summary saved:", summary_path)
print("Output directory:", OUTPUT_DIR)
