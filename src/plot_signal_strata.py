
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "results" / "signal_strata_summary.csv"
OUTPUT_PATH = (
    BASE_DIR / "figures" /
    "signal_disagreement_by_missingness.png"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(INPUT_PATH)

# Yalnızca D_SD sonuçları
plot_data = data[data["target"] == "D_SD"].copy()

group_order = ["Low", "Medium", "High"]
channel_order = ["FHR", "UA", "AFM"]

# Medyan değerleri
medians = plot_data.pivot(
    index="missing_group",
    columns="channel",
    values="median"
).reindex(index=group_order, columns=channel_order)

# Segment sayıları
counts = plot_data.pivot(
    index="missing_group",
    columns="channel",
    values="count"
).reindex(index=group_order, columns=channel_order)

ax = medians.plot(
    kind="bar",
    figsize=(11, 7),
    width=0.75
)

for container, channel in zip(ax.containers, channel_order):
    labels = []

    for group in group_order:
        median_value = medians.loc[group, channel]
        count_value = counts.loc[group, channel]

        labels.append(
            f"{median_value:.2f}\nn={int(count_value)}"
        )

    ax.bar_label(
        container,
        labels=labels,
        padding=3,
        fontsize=8
    )

ax.set_title(
    "Expert Disagreement by Signal Missingness Group",
    fontsize=14,
    pad=18
)

ax.set_xlabel("Signal Missingness Group")
ax.set_ylabel("Median Expert Disagreement (D_SD)")
ax.legend(title="Signal Channel")
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)

plt.xticks(rotation=0)

threshold_text = (
    "Missingness group boundaries (Low / Medium / High):\n"
    "FHR: ≤2.25% / 2.25–5.96% / >5.96%\n"
    "UA: ≤0% / 0–0.98% / >0.98%\n"
    "AFM: ≤80.76% / 80.76–90.04% / >90.04%"
)

plt.figtext(
    0.5,
    0.015,
    threshold_text,
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.12, 1, 1])

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Grafik kaydedildi:", OUTPUT_PATH)
