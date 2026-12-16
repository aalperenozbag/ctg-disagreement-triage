from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "reports/quality_model_analysis_full_grid"

summary = pd.read_csv(
    OUTPUT / "quality_group_summary.csv"
)

groups = ["Low", "Medium", "High"]

for channel in ["FHR", "UA", "AFM"]:

    data = (
        summary[summary["channel"].eq(channel)]
        .set_index("missing_group")
        .loc[groups]
    )

    x = np.arange(3)

    labels = [
        f"{group}\n(n={int(data.loc[group, 'segment_count'])})"
        for group in groups
    ]

    # ----------------------------------------------
    # Figure 1: Expert disagreement
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        x,
        data["D_SD_mean"],
        color="#52789C",
        width=0.55,
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4,
    )

    ax.set_xticks(x, labels)
    ax.set_xlabel("Missingness group")
    ax.set_ylabel("Mean expert disagreement (D_SD)")

    ax.set_title(
        f"{channel}: Missingness and Expert Disagreement"
    )

    ax.set_ylim(
        0,
        data["D_SD_mean"].max() * 1.18,
    )

    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    path = OUTPUT / f"{channel.lower()}_disagreement.png"

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path.name)

    # ----------------------------------------------
    # Figure 2: K1 versus M1
    # ----------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    width = 0.34

    k1 = ax.bar(
        x - width / 2,
        data["K1_MAE"],
        width,
        label="K1: Quality-only",
        color="#52789C",
    )

    m1 = ax.bar(
        x + width / 2,
        data["M1_MAE"],
        width,
        label="M1: Full signal",
        color="#32936F",
    )

    ax.bar_label(k1, fmt="%.3f", padding=3)
    ax.bar_label(m1, fmt="%.3f", padding=3)

    ax.set_xticks(x, labels)
    ax.set_xlabel("Missingness group")
    ax.set_ylabel("Segment-weighted MAE")

    ax.set_title(
        f"{channel}: Full-Grid Model Performance by Missingness"
    )

    ax.set_ylim(0, 2.2)

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.tight_layout()

    path = OUTPUT / f"{channel.lower()}_model_mae.png"

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved:", path.name)


expected = [
    OUTPUT / f"{channel}_{suffix}.png"
    for channel in ["fhr", "ua", "afm"]
    for suffix in ["disagreement", "model_mae"]
]

assert all(
    path.exists() and path.stat().st_size > 0
    for path in expected
)

print("\nGenerated figures:", len(expected))
print("Model training performed: NO")
print("QUALITY VISUALIZATION: PASS")
