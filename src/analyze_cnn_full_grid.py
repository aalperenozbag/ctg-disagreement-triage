from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "results/2026-12-16/ceyda-cnn-scenario-a"
)

OUTPUT = ROOT / "reports/cnn_full_grid_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

KEYS = ["repeat", "outer_fold"]

EXPECTED_FOLDS = {
    (r, f)
    for r in range(1, 4)
    for f in range(1, 6)
}

settings = pd.read_csv(SOURCE / "model_settings.csv")
history = pd.read_csv(SOURCE / "training_history.csv")
inner = pd.read_csv(SOURCE / "inner_validation.csv")
norm = pd.read_csv(SOURCE / "normalization_settings.csv")
metrics = pd.read_csv(SOURCE / "fold_metrics.csv")

folds = pd.read_csv(ROOT / "results/folds.csv")

manifest = json.loads(
    (SOURCE / "run.json").read_text()
)

assert manifest["status"] == "completed"

with open(
    ROOT / "data/processed/firat_ctg.pkl", "rb"
) as f:
    raw = pickle.load(f)

sequence_ids = pd.Index(
    raw["metadata"]["sequence_id"]
)

arrays = {
    channel: np.asarray(
        raw["signals"][channel],
        dtype=np.float32
    )
    for channel in ["fhr", "ua", "afm"]
}


# --------------------------------------------------
# 1. Input validation
# --------------------------------------------------

assert len(settings) == 15
assert len(history) == 2728
assert len(inner) == 45
assert len(norm) == 60
assert len(metrics) == 15

assert len(sequence_ids) == 3701
assert sequence_ids.is_unique

for values in arrays.values():
    assert values.shape == (3701, 1024)
    assert not np.isinf(values).any()

for df in [settings, history, inner, norm, metrics]:

    assert df["scenario"].eq("A").all()
    assert df["model"].eq("CNN").all()
    assert df["reader"].isna().all()

    assert set(
        df[KEYS].itertuples(
            index=False, name=None
        )
    ) == EXPECTED_FOLDS

assert not settings.duplicated(KEYS).any()
assert not metrics.duplicated(KEYS).any()

assert not inner.duplicated(
    KEYS + ["inner_fold"]
).any()

assert inner.groupby(KEYS).size().eq(3).all()

assert not norm.duplicated(
    KEYS + ["phase", "inner_fold"]
).any()

assert norm["phase"].eq("inner").sum() == 45
assert norm["phase"].eq("outer_refit").sum() == 15

inner_history = history[
    history["phase"].eq("inner")
].copy()

refit_history = history[
    history["phase"].eq("outer_refit")
].copy()

assert len(inner_history) == 2212
assert len(refit_history) == 516

assert inner_history["inner_fold"].notna().all()
assert refit_history["inner_fold"].isna().all()

assert inner_history["validation_mae"].notna().all()
assert refit_history["validation_mae"].isna().all()

assert not inner_history.duplicated(
    KEYS + ["inner_fold", "epoch"]
).any()

assert not refit_history.duplicated(
    KEYS + ["epoch"]
).any()

for column in ["train_huber_loss", "seconds"]:

    assert np.isfinite(history[column]).all()
    assert history[column].ge(0).all()

assert np.isfinite(
    inner_history["validation_mae"]
).all()

print("Input structure: PASS")


# --------------------------------------------------
# 2. Inner training and early stopping
# --------------------------------------------------

inner_rows = []

for row in inner.itertuples(index=False):

    group = inner_history[
        inner_history["repeat"].eq(row.repeat)
        & inner_history["outer_fold"].eq(row.outer_fold)
        & inner_history["inner_fold"].eq(row.inner_fold)
    ].sort_values("epoch")

    config = settings[
        settings["repeat"].eq(row.repeat)
        & settings["outer_fold"].eq(row.outer_fold)
    ].iloc[0]

    np.testing.assert_array_equal(
        group["epoch"],
        np.arange(1, len(group) + 1)
    )

    best = group.loc[
        group["validation_mae"].idxmin()
    ]

    assert int(best["epoch"]) == row.best_epoch

    np.testing.assert_allclose(
        best["validation_mae"],
        row.best_mae,
        rtol=0,
        atol=1e-8
    )

    max_epochs = int(config["max_epochs"])
    patience = int(config["patience"])
    trained_epochs = len(group)

    assert trained_epochs == min(
        row.best_epoch + patience,
        max_epochs
    )

    first_mae = group["validation_mae"].iloc[0]
    last_mae = group["validation_mae"].iloc[-1]

    inner_rows.append({
        "repeat": row.repeat,
        "outer_fold": row.outer_fold,
        "inner_fold": row.inner_fold,
        "seed": row.seed,
        "train_size": row.train_size,
        "validation_size": row.validation_size,
        "best_epoch": row.best_epoch,
        "trained_epochs": trained_epochs,
        "max_epochs": max_epochs,
        "patience": patience,
        "stop_reason": (
            "max_epochs"
            if trained_epochs == max_epochs
            else "early_stopping"
        ),
        "first_validation_mae": first_mae,
        "best_validation_mae": row.best_mae,
        "last_validation_mae": last_mae,
        "absolute_mae_improvement": (
            first_mae - row.best_mae
        ),
        "relative_mae_improvement_pct": (
            100 * (first_mae - row.best_mae)
            / first_mae
        ),
        "post_best_mae_increase": (
            last_mae - row.best_mae
        ),
        "first_train_huber_loss": (
            group["train_huber_loss"].iloc[0]
        ),
        "last_train_huber_loss": (
            group["train_huber_loss"].iloc[-1]
        ),
        "epoch_seconds_total": group["seconds"].sum(),
        "mean_epoch_seconds": group["seconds"].mean(),
        "epochs_saved_vs_cap": (
            max_epochs - trained_epochs
        )
    })

inner_summary = pd.DataFrame(inner_rows)

assert len(inner_summary) == 45
assert inner_summary["trained_epochs"].sum() == 2212

print("Inner training and early stopping: PASS")


# --------------------------------------------------
# 3. Outer refit validation
# --------------------------------------------------

outer_rows = []

for row in settings.itertuples(index=False):

    group = inner[
        inner["repeat"].eq(row.repeat)
        & inner["outer_fold"].eq(row.outer_fold)
    ].sort_values("inner_fold")

    best_epochs = group["best_epoch"].tolist()

    assert best_epochs == json.loads(
        row.inner_best_epochs
    )

    selected_epoch = int(np.median(best_epochs))

    assert selected_epoch == row.selected_epochs

    np.testing.assert_allclose(
        group["best_mae"].mean(),
        row.inner_mae,
        rtol=0,
        atol=1e-8
    )

    refit = refit_history[
        refit_history["repeat"].eq(row.repeat)
        & refit_history["outer_fold"].eq(row.outer_fold)
    ].sort_values("epoch")

    assert len(refit) == selected_epoch

    np.testing.assert_array_equal(
        refit["epoch"],
        np.arange(1, selected_epoch + 1)
    )

    metric = metrics[
        metrics["repeat"].eq(row.repeat)
        & metrics["outer_fold"].eq(row.outer_fold)
    ].iloc[0]

    assert metric["selected_epochs"] == selected_epoch

    outer_rows.append({
        "repeat": row.repeat,
        "outer_fold": row.outer_fold,
        "seed": row.seed,
        "inner_best_epochs": json.dumps(best_epochs),
        "selected_epochs": selected_epoch,
        "actual_refit_epochs": len(refit),
        "inner_mae": row.inner_mae,
        "outer_mae": metric["mae"],
        "outer_rmse": metric["rmse"],
        "outer_spearman": metric["spearman"],
        "outer_pr_auc_ap": metric["pr_auc_ap"],
        "first_train_huber_loss": (
            refit["train_huber_loss"].iloc[0]
        ),
        "last_train_huber_loss": (
            refit["train_huber_loss"].iloc[-1]
        ),
        "refit_epoch_seconds_total": (
            refit["seconds"].sum()
        ),
        "adapter_seconds": row.adapter_seconds
    })

outer_summary = pd.DataFrame(outer_rows)

assert len(outer_summary) == 15

assert outer_summary[
    "actual_refit_epochs"
].sum() == 516

print("Outer refit validation: PASS")


# --------------------------------------------------
# 4. Independent normalization validation
# --------------------------------------------------

assert norm["afm_representation"].eq(
    "availability_mask"
).all()

assert norm[
    "missing_fill_after_normalization"
].eq(0).all()

normalization_rows = []

for row in norm.itertuples(index=False):

    group = folds[
        folds["repeat"].eq(row.repeat)
        & folds["outer_fold"].eq(row.outer_fold)
    ]

    outer_train = group[
        group["outer_role"].eq("train")
    ]

    outer_test = group[
        group["outer_role"].eq("test")
    ]

    assert set(
        outer_train["source_record_group"]
    ).isdisjoint(
        outer_test["source_record_group"]
    )

    if row.phase == "inner":

        train = outer_train[
            outer_train["inner_fold"].ne(row.inner_fold)
        ]

        validation = outer_train[
            outer_train["inner_fold"].eq(row.inner_fold)
        ]

        assert set(
            train["source_record_group"]
        ).isdisjoint(
            validation["source_record_group"]
        )

        saved = inner[
            inner["repeat"].eq(row.repeat)
            & inner["outer_fold"].eq(row.outer_fold)
            & inner["inner_fold"].eq(row.inner_fold)
        ]

        assert len(saved) == 1

        assert len(train) == saved["train_size"].iloc[0]

        assert len(validation) == saved[
            "validation_size"
        ].iloc[0]

    else:

        assert row.phase == "outer_refit"

        train = outer_train

        saved = metrics[
            metrics["repeat"].eq(row.repeat)
            & metrics["outer_fold"].eq(row.outer_fold)
        ]

        assert len(saved) == 1

        assert len(train) == saved["train_size"].iloc[0]

        assert len(outer_test) == saved[
            "test_size"
        ].iloc[0]

    positions = sequence_ids.get_indexer(
        train["sequence_id"]
    )

    assert (positions >= 0).all()

    for channel in ["fhr", "ua"]:

        values = arrays[channel][positions]

        valid = values[
            np.isfinite(values)
        ].astype(np.float64)

        assert len(valid) > 0

        expected_mean = float(
            np.float32(valid.mean())
        )

        std = valid.std(ddof=0)

        if not np.isfinite(std) or std == 0:
            std = 1.0

        expected_std = float(np.float32(std))

        saved_mean = getattr(row, f"{channel}_mean")
        saved_std = getattr(row, f"{channel}_std")

        np.testing.assert_allclose(
            saved_mean,
            expected_mean,
            rtol=0,
            atol=1e-5
        )

        np.testing.assert_allclose(
            saved_std,
            expected_std,
            rtol=0,
            atol=1e-5
        )

        normalization_rows.append({
            "repeat": row.repeat,
            "outer_fold": row.outer_fold,
            "phase": row.phase,
            "inner_fold": row.inner_fold,
            "channel": channel,
            "train_size": len(train),
            "valid_sample_count": len(valid),
            "saved_mean": saved_mean,
            "recomputed_mean": expected_mean,
            "mean_absolute_difference": (
                abs(saved_mean - expected_mean)
            ),
            "saved_std": saved_std,
            "recomputed_std": expected_std,
            "std_absolute_difference": (
                abs(saved_std - expected_std)
            ),
            "status": "PASS"
        })

normalization_validation = pd.DataFrame(
    normalization_rows
)

assert len(normalization_validation) == 120

normalization_summary = (
    norm[
        ["fhr_mean", "fhr_std", "ua_mean", "ua_std"]
    ]
    .describe()
    .T
    .reset_index()
    .rename(columns={"index": "parameter"})
)

print("Train-only normalization: PASS")


# --------------------------------------------------
# 5. Epoch statistics
# --------------------------------------------------

epoch_statistics = pd.DataFrame({
    "inner_best_epoch": (
        inner_summary["best_epoch"].describe()
    ),
    "inner_trained_epochs": (
        inner_summary["trained_epochs"].describe()
    ),
    "outer_selected_epochs": (
        outer_summary["selected_epochs"].describe()
    )
}).T.reset_index().rename(
    columns={"index": "epoch_type"}
)

tables = {
    "inner_training_summary.csv": inner_summary,
    "outer_refit_summary.csv": outer_summary,
    "normalization_validation.csv": (
        normalization_validation
    ),
    "normalization_summary.csv": normalization_summary,
    "epoch_statistics.csv": epoch_statistics
}

for name, df in tables.items():

    df.to_csv(OUTPUT / name, index=False)

    print(name, df.shape)


# --------------------------------------------------
# 6. Figure helper
# --------------------------------------------------

def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        OUTPUT / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# --------------------------------------------------
# 7. Epoch distribution
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.boxplot(
    [
        inner_summary["best_epoch"],
        inner_summary["trained_epochs"],
        outer_summary["selected_epochs"]
    ],
    tick_labels=[
        "Inner best",
        "Inner trained",
        "Outer refit"
    ],
    patch_artist=True,
    boxprops={"facecolor": "#A8C4DE"}
)

ax.set_ylabel("Epoch")
ax.set_title("CNN Epoch Selection and Training Distribution")
ax.set_ylim(0, 105)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "epoch_distribution.png")


# --------------------------------------------------
# 8. Outer selected epochs
# --------------------------------------------------

labels = [
    f"R{r} O{f}"
    for r, f in outer_summary[KEYS].itertuples(
        index=False, name=None
    )
]

fig, ax = plt.subplots(figsize=(12, 5))

bars = ax.bar(
    labels,
    outer_summary["selected_epochs"],
    color=[
        {
            1: "#52789C",
            2: "#32936F",
            3: "#9376B5"
        }[r]
        for r in outer_summary["repeat"]
    ]
)

ax.bar_label(bars, padding=3)
ax.set_ylim(0, 55)
ax.set_ylabel("Selected epochs")
ax.set_title("CNN Outer Refit Epoch Selection")
ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "outer_selected_epochs.png")


# --------------------------------------------------
# 9. Validation MAE improvement
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

for row in inner_summary.itertuples(index=False):

    ax.plot(
        [0, 1],
        [
            row.first_validation_mae,
            row.best_validation_mae
        ],
        color="#52789C",
        alpha=0.22
    )

means = [
    inner_summary["first_validation_mae"].mean(),
    inner_summary["best_validation_mae"].mean()
]

ax.plot(
    [0, 1],
    means,
    color="#32936F",
    marker="o",
    linewidth=3,
    label="Mean across inner folds"
)

ax.set_xticks(
    [0, 1],
    ["First epoch", "Best epoch"]
)

ax.set_ylabel("Validation MAE")
ax.set_title("CNN Validation MAE Improvement")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "validation_mae_improvement.png")


# --------------------------------------------------
# 10. Representative learning curves
# --------------------------------------------------

ordered = inner_summary.sort_values(
    ["best_epoch", "repeat", "outer_fold", "inner_fold"]
).reset_index(drop=True)

examples = [
    ("Shortest best epoch", ordered.iloc[0]),
    ("Median-ranked best epoch", ordered.iloc[len(ordered)//2]),
    ("Longest best epoch", ordered.iloc[-1])
]

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 8)
)

for i, (label, row) in enumerate(examples):

    group = inner_history[
        inner_history["repeat"].eq(row["repeat"])
        & inner_history["outer_fold"].eq(row["outer_fold"])
        & inner_history["inner_fold"].eq(row["inner_fold"])
    ].sort_values("epoch")

    axes[0, i].plot(
        group["epoch"],
        group["train_huber_loss"],
        color="#52789C"
    )

    axes[1, i].plot(
        group["epoch"],
        group["validation_mae"],
        color="#32936F"
    )

    for ax in [axes[0, i], axes[1, i]]:

        ax.axvline(
            row["best_epoch"],
            color="#C45B5B",
            linestyle="--",
            label="Best epoch"
        )

        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    axes[0, i].set_title(
        f"{label}\n"
        f"R{int(row['repeat'])} "
        f"O{int(row['outer_fold'])} "
        f"I{int(row['inner_fold'])}"
    )

    axes[0, i].set_ylabel("Training Huber loss")
    axes[1, i].set_ylabel("Validation MAE")

fig.suptitle(
    "Representative CNN Learning Curves",
    fontsize=15
)

save_figure(fig, "representative_learning_curves.png")


# --------------------------------------------------
# 11. Normalization distributions
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 8)
)

for ax, column in zip(
    axes.flat,
    ["fhr_mean", "fhr_std", "ua_mean", "ua_std"]
):

    ax.boxplot(
        [
            norm.loc[norm["phase"].eq("inner"), column],
            norm.loc[norm["phase"].eq("outer_refit"), column]
        ],
        tick_labels=["Inner", "Outer refit"],
        patch_artist=True,
        boxprops={"facecolor": "#A8C4DE"}
    )

    ax.set_title(column)
    ax.grid(axis="y", alpha=0.2)

fig.suptitle(
    "Train-Only Normalization Parameters",
    fontsize=15
)

save_figure(fig, "normalization_distribution.png")


# --------------------------------------------------
# 12. Early stopping efficiency
# --------------------------------------------------

budget = inner_summary["max_epochs"].sum()
used = inner_summary["trained_epochs"].sum()
saved = budget - used

fig, ax = plt.subplots(figsize=(9, 4))

ax.barh(
    ["Inner training"],
    [used],
    color="#52789C",
    label="Executed epochs"
)

ax.barh(
    ["Inner training"],
    [saved],
    left=[used],
    color="#C9D2DC",
    label="Unused epoch budget"
)

ax.text(
    used / 2,
    0,
    f"{used:,}",
    ha="center",
    va="center",
    color="white"
)

ax.text(
    used + saved / 2,
    0,
    f"{saved:,}",
    ha="center",
    va="center"
)

ax.set_xlabel("Epoch count")
ax.set_title("CNN Early Stopping Efficiency")
ax.legend()

save_figure(fig, "early_stopping_efficiency.png")


# --------------------------------------------------
# 13. Final checks
# --------------------------------------------------

assert len(list(OUTPUT.glob("*.csv"))) == 5
assert len(list(OUTPUT.glob("*.png"))) == 6

for path in OUTPUT.iterdir():
    assert path.stat().st_size > 0

print("\n--- EPOCH STATISTICS ---")
print(epoch_statistics.to_string(index=False))

print("\n--- STOP REASONS ---")
print(inner_summary["stop_reason"].value_counts())

print("\nEpoch budget:", budget)
print("Executed epochs:", used)
print("Unused epochs:", saved)

print(
    "Unused epoch budget percentage:",
    100 * saved / budget
)

print(
    "\nMaximum normalization mean difference:",
    normalization_validation[
        "mean_absolute_difference"
    ].max()
)

print(
    "Maximum normalization std difference:",
    normalization_validation[
        "std_absolute_difference"
    ].max()
)

print("\nCNN FULL-GRID ANALYSIS: PASS")
