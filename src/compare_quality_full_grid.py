from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

PILOT = ROOT / "reports/quality_model_analysis"
OUTPUT = ROOT / "reports/quality_model_analysis_full_grid"

OUTPUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load pilot and full-grid results
# --------------------------------------------------

pilot = pd.read_csv(
    PILOT / "quality_group_summary.csv"
)

full = pd.read_csv(
    OUTPUT / "quality_group_summary.csv"
)

pilot_thresholds = pd.read_csv(
    PILOT / "missingness_thresholds.csv"
)

full_thresholds = pd.read_csv(
    OUTPUT / "missingness_thresholds.csv"
)


# --------------------------------------------------
# 2. Validate comparability
# --------------------------------------------------

pd.testing.assert_frame_equal(
    pilot_thresholds,
    full_thresholds
)

assert len(pilot) == 9
assert len(full) == 9

comparison = pilot.merge(
    full,
    on=["channel", "missing_group"],
    suffixes=("_pilot", "_full"),
    validate="one_to_one"
)

assert len(comparison) == 9

for col in [
    "segment_count",
    "source_group_count",
    "missing_ratio_mean",
    "missing_ratio_min",
    "missing_ratio_max",
    "D_SD_mean",
    "D_SD_median",
    "D_SD_std"
]:

    np.testing.assert_allclose(
        comparison[f"{col}_pilot"],
        comparison[f"{col}_full"],
        rtol=0,
        atol=1e-9
    )

print("Missingness thresholds: PASS")
print("Quality group comparability: PASS")


# --------------------------------------------------
# 3. Calculate performance improvements
# --------------------------------------------------

for model in ["K1", "M1"]:

    comparison[f"{model}_improvement"] = (
        comparison[f"{model}_MAE_pilot"]
        - comparison[f"{model}_MAE_full"]
    )

    comparison[f"{model}_improvement_pct"] = (
        100
        * comparison[f"{model}_improvement"]
        / comparison[f"{model}_MAE_pilot"]
    )

comparison["M1_advantage_change_pp"] = (
    comparison["MAE_reduction_pct_full"]
    - comparison["MAE_reduction_pct_pilot"]
)

comparison.to_csv(
    OUTPUT / "pilot_vs_full_grid_quality.csv",
    index=False
)


# --------------------------------------------------
# 4. Prepare figure labels
# --------------------------------------------------

plot_data = (
    comparison
    .set_index(["channel", "missing_group"])
    .loc[
        [
            (channel, group)
            for channel in ["FHR", "UA", "AFM"]
            for group in ["Low", "Medium", "High"]
        ]
    ]
    .reset_index()
)

labels = [
    f"{row.channel}\n{row.missing_group}"
    for row in plot_data.itertuples()
]

x = np.arange(len(plot_data))
width = 0.35


# --------------------------------------------------
# 5. M1 pilot versus full-grid MAE
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

pilot_bars = ax.bar(
    x - width / 2,
    plot_data["M1_MAE_pilot"],
    width,
    label="Pilot",
    color="#52789C"
)

full_bars = ax.bar(
    x + width / 2,
    plot_data["M1_MAE_full"],
    width,
    label="Full-grid",
    color="#32936F"
)

ax.bar_label(
    pilot_bars, fmt="%.3f",
    padding=3, fontsize=8
)

ax.bar_label(
    full_bars, fmt="%.3f",
    padding=3, fontsize=8
)

ax.set_xticks(x, labels)
ax.set_ylim(0, 0.60)

ax.set_title(
    "M1: Pilot versus Full-Grid Performance"
)

ax.set_ylabel("Segment-weighted MAE")
ax.set_xlabel("Channel and missingness group")

ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "pilot_vs_full_grid_m1_mae.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 6. Relative MAE improvement
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 6))

k1_bars = ax.bar(
    x - width / 2,
    plot_data["K1_improvement_pct"],
    width,
    label="K1",
    color="#52789C"
)

m1_bars = ax.bar(
    x + width / 2,
    plot_data["M1_improvement_pct"],
    width,
    label="M1",
    color="#32936F"
)

ax.bar_label(
    k1_bars, fmt="%.2f%%",
    padding=3, fontsize=8
)

ax.bar_label(
    m1_bars, fmt="%.2f%%",
    padding=3, fontsize=8
)

ax.axhline(
    0, color="black",
    linewidth=0.8
)

ax.set_xticks(x, labels)
ax.set_ylim(-0.8, 6)

ax.set_title(
    "Effect of Full-Grid Optimization by Missingness"
)

ax.set_ylabel("Relative MAE reduction (%)")
ax.set_xlabel("Channel and missingness group")

ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUTPUT / "full_grid_mae_improvement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# --------------------------------------------------
# 7. Output validation
# --------------------------------------------------

for name in [
    "pilot_vs_full_grid_quality.csv",
    "pilot_vs_full_grid_m1_mae.png",
    "full_grid_mae_improvement.png"
]:

    path = OUTPUT / name

    assert path.exists()
    assert path.stat().st_size > 0

    print(name, ": PASS")

print("\n--- IMPROVEMENT SUMMARY ---")

print(
    comparison[
        [
            "channel",
            "missing_group",
            "K1_improvement_pct",
            "M1_improvement_pct",
            "M1_advantage_change_pp"
        ]
    ].to_string(index=False)
)

print(
    "\nK1 improved groups:",
    int((comparison["K1_improvement"] > 0).sum()),
    "/ 9"
)

print(
    "M1 improved groups:",
    int((comparison["M1_improvement"] > 0).sum()),
    "/ 9"
)

print(
    "M1 advantage increased:",
    int(
        (comparison["M1_advantage_change_pp"] > 0).sum()
    ),
    "/ 9"
)

print("\nPILOT VS FULL-GRID COMPARISON: PASS")
