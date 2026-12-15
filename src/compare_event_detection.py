
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from event_detection import calculate_fhr_event_features


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR = BASE_DIR / "reports" / "event_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INTERPOLATION_THRESHOLD = 0.20

SCENARIOS = [
    "A_original",
    "B_interpolation_filter",
    "C_observed_samples_only"
]

EVENT_TYPES = ["fhr_acc", "fhr_dec"]


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

with open(
    DATA_DIR / "firat_ctg_preprocessed.pkl", "rb"
) as f:
    data = pickle.load(f)

metadata = data["metadata"]
fhr = data["signals"]["fhr"]
masks = data["masks"]

features = pd.read_csv(
    DATA_DIR / "features.csv"
)

assert np.array_equal(
    metadata["sequence_id"].to_numpy(),
    features["sequence_id"].to_numpy()
)

assert metadata["sequence_id"].is_unique

print("Total segments:", len(metadata))


# --------------------------------------------------
# 3. EVENT SUMMARY FUNCTION
# --------------------------------------------------

def summarize_events(events, evaluable):

    if not evaluable:

        return {
            "candidate_count": np.nan,
            "mean_duration_s": np.nan,
            "max_duration_s": np.nan,
            "mean_amplitude": np.nan,
            "max_amplitude": np.nan,
            "total_area": np.nan
        }

    durations = [
        event["duration_s"] for event in events
    ]

    amplitudes = [
        event["amplitude"] for event in events
    ]

    areas = [
        event["area"] for event in events
    ]

    return {
        "candidate_count": len(events),

        "mean_duration_s": (
            np.mean(durations)
            if durations else np.nan
        ),

        "max_duration_s": (
            np.max(durations)
            if durations else np.nan
        ),

        "mean_amplitude": (
            np.mean(amplitudes)
            if amplitudes else np.nan
        ),

        "max_amplitude": (
            np.max(amplitudes)
            if amplitudes else np.nan
        ),

        "total_area": (
            np.sum(areas)
            if areas else 0.0
        )
    }


# --------------------------------------------------
# 4. COMPARE THREE SCENARIOS
# --------------------------------------------------

segment_rows = []
event_rows = []

for i in range(len(metadata)):

    sequence_id = int(
        metadata.iloc[i]["sequence_id"]
    )

    signal = fhr[i]

    outlier_mask = masks[
        "fhr_processed_outliers"
    ][i]

    interpolation_mask = masks[
        "fhr_interpolated"
    ][i]

    # ----------------------------------------------
    # SCENARIO A: ORIGINAL ALGORITHM
    # ----------------------------------------------

    features_a, events_a = (
        calculate_fhr_event_features(
            signal,
            outlier_mask,
            return_events=True
        )
    )

    # Verify original features against existing CSV

    for name, value in features_a.items():

        expected = features.iloc[i][name]

        assert np.isclose(
            value,
            expected,
            equal_nan=True,
            rtol=1e-10,
            atol=1e-10
        ), f"Original mismatch: {sequence_id}, {name}"

    # ----------------------------------------------
    # SCENARIO B: FILTER INTERPOLATED EVENTS
    # ----------------------------------------------

    events_b = {
        "baseline": events_a["baseline"],
        "fhr_acc": [],
        "fhr_dec": []
    }

    for event_type in EVENT_TYPES:

        for event in events_a[event_type]:

            start = event["start"]
            end = event["end"]

            ratio = interpolation_mask[
                start:end
            ].mean()

            if ratio <= INTERPOLATION_THRESHOLD:

                events_b[event_type].append(event)

    # ----------------------------------------------
    # SCENARIO C: MASK INTERPOLATED SAMPLES
    # ----------------------------------------------

    combined_mask = (
        outlier_mask | interpolation_mask
    )

    _, events_c = calculate_fhr_event_features(
        signal,
        combined_mask,
        return_events=True
    )

    scenario_events = {
        "A_original": events_a,
        "B_interpolation_filter": events_b,
        "C_observed_samples_only": events_c
    }

    # ----------------------------------------------
    # COLLECT RESULTS
    # ----------------------------------------------

    for scenario, events in scenario_events.items():

        evaluable = np.isfinite(
            events["baseline"]
        )

        for event_type in EVENT_TYPES:

            selected_events = events[event_type]

            summary = summarize_events(
                selected_events,
                evaluable
            )

            segment_rows.append({

                "sequence_id": sequence_id,

                "scenario": scenario,

                "event_type": event_type,

                "evaluable": evaluable,

                "baseline": events["baseline"],

                **summary
            })

            for event in selected_events:

                start = event["start"]
                end = event["end"]

                event_rows.append({

                    "sequence_id": sequence_id,

                    "scenario": scenario,

                    "event_type": event_type,

                    "start_sample": start,

                    "end_sample": end,

                    "duration_s": event["duration_s"],

                    "amplitude": event["amplitude"],

                    "area": event["area"],

                    "interpolated_ratio": float(
                        interpolation_mask[
                            start:end
                        ].mean()
                    )
                })

    if (i + 1) % 500 == 0:

        print(
            f"Processed {i + 1}/{len(metadata)}"
        )


# --------------------------------------------------
# 5. SAVE DETAILED RESULTS
# --------------------------------------------------

segment_df = pd.DataFrame(segment_rows)

event_df = pd.DataFrame(event_rows)

segment_df.to_csv(
    OUTPUT_DIR / "segment_comparison.csv",
    index=False
)

event_df.to_csv(
    OUTPUT_DIR / "event_comparison.csv",
    index=False
)


# --------------------------------------------------
# 6. GLOBAL COMPARISON
# --------------------------------------------------

summary_rows = []

for scenario in SCENARIOS:

    for event_type in EVENT_TYPES:

        segments = segment_df[
            (segment_df["scenario"] == scenario)
            &
            (segment_df["event_type"] == event_type)
        ]

        events = event_df[
            (event_df["scenario"] == scenario)
            &
            (event_df["event_type"] == event_type)
        ]

        evaluable_count = int(
            segments["evaluable"].sum()
        )

        positive_segments = int(
            (segments["candidate_count"] > 0).sum()
        )

        summary_rows.append({

            "scenario": scenario,

            "event_type": event_type,

            "total_segments": len(segments),

            "evaluable_segments": evaluable_count,

            "not_evaluable_segments": (
                len(segments) - evaluable_count
            ),

            "segments_with_events": positive_segments,

            "total_events": len(events),

            "mean_duration_s": events[
                "duration_s"
            ].mean(),

            "median_duration_s": events[
                "duration_s"
            ].median(),

            "mean_amplitude": events[
                "amplitude"
            ].mean(),

            "median_amplitude": events[
                "amplitude"
            ].median(),

            "max_amplitude": events[
                "amplitude"
            ].max(),

            "mean_interpolated_ratio": events[
                "interpolated_ratio"
            ].mean(),

            "events_with_interpolation": int(
                (events["interpolated_ratio"] > 0).sum()
            )
        })


summary_df = pd.DataFrame(summary_rows)


# --------------------------------------------------
# 7. CHANGE RELATIVE TO ORIGINAL
# --------------------------------------------------

original_counts = (
    summary_df[
        summary_df["scenario"] == "A_original"
    ]
    .set_index("event_type")["total_events"]
    .to_dict()
)

summary_df["event_count_change_pct"] = (
    summary_df.apply(
        lambda row: 100 * (
            row["total_events"]
            / original_counts[row["event_type"]]
            - 1
        ),
        axis=1
    )
)

summary_df.to_csv(
    OUTPUT_DIR / "comparison_summary.csv",
    index=False
)

print("\n--- GLOBAL EVENT COMPARISON ---")

print(
    summary_df.round(4).to_string(index=False)
)


# --------------------------------------------------
# 8. SEGMENT-LEVEL COUNT CHANGES
# --------------------------------------------------

count_pivot = segment_df.pivot(
    index=["sequence_id", "event_type"],
    columns="scenario",
    values="candidate_count"
)

print("\n--- SEGMENT-LEVEL CHANGES ---")

for event_type in EVENT_TYPES:

    subset = count_pivot.xs(
        event_type,
        level="event_type"
    )

    print("\nEvent type:", event_type)

    for scenario in SCENARIOS[1:]:

        valid = (
            subset["A_original"].notna()
            & subset[scenario].notna()
        )

        difference = (
            subset.loc[valid, scenario]
            - subset.loc[valid, "A_original"]
        )

        print("\nScenario:", scenario)

        print(
            "Comparable segments:",
            int(valid.sum())
        )

        print(
            "Unchanged:",
            int((difference == 0).sum())
        )

        print(
            "Decreased:",
            int((difference < 0).sum())
        )

        print(
            "Increased:",
            int((difference > 0).sum())
        )

count_pivot.to_csv(
    OUTPUT_DIR / "segment_count_changes.csv"
)


# --------------------------------------------------
# 9. COMPARISON FIGURES
# --------------------------------------------------

plot_df = summary_df.pivot(
    index="scenario",
    columns="event_type",
    values="total_events"
).reindex(SCENARIOS)

ax = plot_df.plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title(
    "FHR Event Counts Across Detection Scenarios"
)

ax.set_xlabel("Scenario")
ax.set_ylabel("Number of Event Candidates")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_event_count_comparison.png",
    dpi=300
)

plt.close()


plot_df = summary_df.pivot(
    index="scenario",
    columns="event_type",
    values="mean_amplitude"
).reindex(SCENARIOS)

ax = plot_df.plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title(
    "Mean Event Amplitude Across Detection Scenarios"
)

ax.set_xlabel("Scenario")
ax.set_ylabel("Mean Amplitude (bpm)")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_amplitude_comparison.png",
    dpi=300
)

plt.close()


plot_df = summary_df.pivot(
    index="scenario",
    columns="event_type",
    values="mean_duration_s"
).reindex(SCENARIOS)

ax = plot_df.plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title(
    "Mean Event Duration Across Detection Scenarios"
)

ax.set_xlabel("Scenario")
ax.set_ylabel("Mean Duration (s)")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_duration_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. COMPLETION
# --------------------------------------------------

print("\n--- COMPARISON COMPLETED ---")

print("Segment-level rows:", len(segment_df))
print("Event-level rows:", len(event_df))
print("Original CSV validation: PASS")
print("Output directory:", OUTPUT_DIR)
print("Original features.csv was not modified.")
