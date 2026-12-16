from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "reports/quality_model_analysis_full_grid"

OUTPUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

pred = pd.read_csv(
    ROOT / "results/stage-6-full-grid/predictions.csv.gz"
)

features = pd.read_csv(
    ROOT / "data/processed/features.csv"
)

quality_columns = [
    "fhr_missing_ratio",
    "ua_missing_ratio",
    "afm_missing_ratio",
]

features = features[
    ["sequence_id"] + quality_columns
].copy()

pred = pred[
    pred["model"].isin(["K1", "M1"])
].copy()


# --------------------------------------------------
# 2. Validate predictions
# --------------------------------------------------

assert len(features) == 3701
assert features["sequence_id"].is_unique

assert len(pred) == 3701 * 3 * 2

assert not pred.duplicated(
    ["sequence_id", "repeat", "model"]
).any()

assert pred["scenario"].eq("A").all()
assert pred["target"].eq("D_SD").all()

assert np.isfinite(
    pred[["y_true", "y_pred"]]
).all().all()

assert pred.groupby(
    "sequence_id"
)["y_true"].nunique().eq(1).all()

assert pred.groupby(
    "sequence_id"
)["source_record_group"].nunique().eq(1).all()

assert pred.groupby(
    ["sequence_id", "model"]
)["repeat"].nunique().eq(3).all()

keys = [
    "sequence_id",
    "source_record_group",
    "repeat",
    "outer_fold",
    "seed",
]

k1 = pred[pred["model"].eq("K1")]
m1 = pred[pred["model"].eq("M1")]

paired = k1.merge(
    m1,
    on=keys,
    suffixes=("_k1", "_m1"),
    validate="one_to_one",
)

assert len(paired) == 3701 * 3

assert np.allclose(
    paired["y_true_k1"],
    paired["y_true_m1"],
)

assert paired["D_high_k1"].eq(
    paired["D_high_m1"]
).all()

print("Prediction alignment: PASS")


# --------------------------------------------------
# 3. Calculate paired prediction errors
# --------------------------------------------------

paired["k1_abs_error"] = (
    paired["y_true_k1"] -
    paired["y_pred_k1"]
).abs()

paired["m1_abs_error"] = (
    paired["y_true_m1"] -
    paired["y_pred_m1"]
).abs()


# --------------------------------------------------
# 4. Aggregate repeats per segment
# --------------------------------------------------

segment = paired.groupby(
    ["sequence_id", "source_record_group"],
    as_index=False,
).agg(
    D_SD=("y_true_k1", "first"),
    k1_mean_abs_error=("k1_abs_error", "mean"),
    m1_mean_abs_error=("m1_abs_error", "mean"),
    repeat_count=("repeat", "nunique"),
)

assert len(segment) == 3701
assert segment["repeat_count"].eq(3).all()

segment = segment.merge(
    features,
    on="sequence_id",
    validate="one_to_one",
)

assert len(segment) == 3701

assert segment[quality_columns].notna().all().all()

segment["absolute_error_reduction"] = (
    segment["k1_mean_abs_error"] -
    segment["m1_mean_abs_error"]
)


# --------------------------------------------------
# 5. Missingness groups
# --------------------------------------------------

threshold_records = []
summary_records = []

for channel in ["fhr", "ua", "afm"]:

    column = f"{channel}_missing_ratio"

    q1, q2 = segment[column].quantile(
        [1 / 3, 2 / 3]
    ).tolist()

    group_column = f"{channel}_missing_group"

    segment[group_column] = np.select(
        [
            segment[column] <= q1,
            segment[column] <= q2,
        ],
        [
            "Low",
            "Medium",
        ],
        default="High",
    )

    threshold_records.append({
        "channel": channel.upper(),
        "lower_threshold": q1,
        "upper_threshold": q2,
        "threshold_scope": "full_dataset_descriptive",
    })

    print(f"\n=== {channel.upper()} GROUPS ===")

    for group in ["Low", "Medium", "High"]:

        subset = segment[
            segment[group_column].eq(group)
        ]

        assert len(subset) > 0

        k1_mae = subset["k1_mean_abs_error"].mean()
        m1_mae = subset["m1_mean_abs_error"].mean()

        summary_records.append({
            "channel": channel.upper(),
            "missing_group": group,
            "segment_count": len(subset),
            "source_group_count": (
                subset["source_record_group"].nunique()
            ),
            "missing_ratio_mean": subset[column].mean(),
            "missing_ratio_min": subset[column].min(),
            "missing_ratio_max": subset[column].max(),
            "D_SD_mean": subset["D_SD"].mean(),
            "D_SD_median": subset["D_SD"].median(),
            "D_SD_std": subset["D_SD"].std(),
            "K1_MAE": k1_mae,
            "M1_MAE": m1_mae,
            "MAE_reduction": k1_mae - m1_mae,
            "MAE_reduction_pct": (
                100 * (k1_mae - m1_mae) / k1_mae
                if k1_mae > 0 else np.nan
            ),
            "M1_lower_error_pct": (
                100 * (
                    subset["absolute_error_reduction"] > 0
                ).mean()
            ),
        })

        print(
            group,
            "| Segments:", len(subset),
            "| D_SD:", round(subset["D_SD"].mean(), 4),
            "| K1 MAE:", round(k1_mae, 4),
            "| M1 MAE:", round(m1_mae, 4),
        )


# --------------------------------------------------
# 6. Save results
# --------------------------------------------------

summary = pd.DataFrame(summary_records)
thresholds = pd.DataFrame(threshold_records)

assert len(summary) == 9

assert summary.groupby(
    "channel"
)["segment_count"].sum().eq(3701).all()

segment.to_csv(
    OUTPUT / "segment_level_errors.csv",
    index=False,
)

summary.to_csv(
    OUTPUT / "quality_group_summary.csv",
    index=False,
)

thresholds.to_csv(
    OUTPUT / "missingness_thresholds.csv",
    index=False,
)

print("\n=== QUALITY GROUP SUMMARY ===")
print(summary.round(4).to_string(index=False))

print("\n=== OVERALL SEGMENT-WEIGHTED MAE ===")
print(
    "K1:",
    segment["k1_mean_abs_error"].mean(),
)
print(
    "M1:",
    segment["m1_mean_abs_error"].mean(),
)

print("\nSegment aggregation: PASS")
print("Quality group coverage: PASS")
print("Saved:", OUTPUT)
print("Model training performed: NO")
print("QUALITY MODEL ANALYSIS: PASS")
