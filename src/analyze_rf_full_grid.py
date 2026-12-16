from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "results/2026-12-16/ceyda-rf-scenario-a"
)

OUTPUT = ROOT / "reports/rf_full_grid_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

KEYS = ["repeat", "outer_fold"]

PARAMS = [
    "n_estimators",
    "max_depth",
    "min_samples_leaf"
]

EXPECTED_FOLDS = {
    (r, f)
    for r in range(1, 4)
    for f in range(1, 6)
}

settings = pd.read_csv(SOURCE / "model_settings.csv")
search = pd.read_csv(SOURCE / "parameter_search.csv")
importance = pd.read_csv(SOURCE / "feature_importance.csv")

features = pd.read_csv(
    ROOT / "data/processed/features.csv"
).set_index("sequence_id")

folds = pd.read_csv(ROOT / "results/folds.csv")


# --------------------------------------------------
# 1. Validate input structure
# --------------------------------------------------

assert len(settings) == 15
assert len(search) == 180
assert len(importance) == 1290
assert features.shape == (3701, 90)

for df in [settings, search, importance, folds]:

    assert set(
        df[KEYS].itertuples(index=False, name=None)
    ) == EXPECTED_FOLDS

assert not settings.duplicated(KEYS).any()

assert not search.duplicated(KEYS + PARAMS).any()

assert not importance.duplicated(
    KEYS + ["feature"]
).any()

assert search.groupby(KEYS).size().eq(12).all()

assert importance.groupby(KEYS).size().eq(86).all()

assert np.isfinite(search["inner_mae"]).all()
assert np.isfinite(importance["importance"]).all()
assert importance["importance"].ge(0).all()

search["max_depth"] = (
    search["max_depth"].fillna(-1).astype(int)
)

reference_grid = None

for _, group in search.groupby(KEYS):

    grid = set(
        group[PARAMS].itertuples(
            index=False, name=None
        )
    )

    if reference_grid is None:
        reference_grid = grid
    else:
        assert grid == reference_grid

print("Input structure: PASS")


# --------------------------------------------------
# 2. Hyperparameter selection
# --------------------------------------------------

selection_rows = []
margin_rows = []

for row in settings.itertuples(index=False):

    selected = json.loads(row.settings)

    depth = selected["max_depth"]

    if depth is None:
        depth = -1

    candidates = search[
        search["repeat"].eq(row.repeat)
        & search["outer_fold"].eq(row.outer_fold)
    ]

    matched = candidates[
        candidates["n_estimators"].eq(
            selected["n_estimators"]
        )
        & candidates["max_depth"].eq(depth)
        & candidates["min_samples_leaf"].eq(
            selected["min_samples_leaf"]
        )
    ]

    assert len(matched) == 1

    selected_mae = matched["inner_mae"].iloc[0]

    ordered = candidates["inner_mae"].sort_values()

    np.testing.assert_allclose(
        selected_mae,
        ordered.iloc[0],
        rtol=0,
        atol=1e-9
    )

    np.testing.assert_allclose(
        selected_mae,
        row.inner_mae,
        rtol=0,
        atol=1e-9
    )

    assert row.trees == selected["n_estimators"]

    selection_rows.append({
        "repeat": row.repeat,
        "outer_fold": row.outer_fold,
        "seed": row.seed,
        "n_estimators": selected["n_estimators"],
        "max_depth": depth,
        "min_samples_leaf": selected["min_samples_leaf"],
        "inner_mae": selected_mae
    })

    margin_rows.append({
        "repeat": row.repeat,
        "outer_fold": row.outer_fold,
        "selected_inner_mae": selected_mae,
        "second_best_mae": ordered.iloc[1],
        "selection_margin": (
            ordered.iloc[1] - ordered.iloc[0]
        )
    })

selection = pd.DataFrame(selection_rows)

margins = pd.DataFrame(margin_rows)

grid_summary = (
    search.groupby(PARAMS)["inner_mae"]
    .agg(
        mean_inner_mae="mean",
        std_inner_mae="std",
        min_inner_mae="min",
        max_inner_mae="max",
        fold_count="count"
    )
    .reset_index()
    .sort_values("mean_inner_mae")
)

frequency = (
    selection.groupby(PARAMS)
    .size()
    .reset_index(name="selection_count")
)

grid_summary = grid_summary.merge(
    frequency,
    on=PARAMS,
    how="left",
    validate="one_to_one"
)

grid_summary["selection_count"] = (
    grid_summary["selection_count"]
    .fillna(0)
    .astype(int)
)

assert grid_summary["selection_count"].sum() == 15

print("Hyperparameter selection: PASS")


# --------------------------------------------------
# 3. Feature importance
# --------------------------------------------------

def classify_feature(name):

    if name.startswith("fhr_ua_"):
        return "Cross-channel"

    if name.startswith("fhr_"):
        return "FHR"

    if name.startswith("ua_"):
        return "UA"

    if name.startswith("afm_"):
        return "AFM"

    raise ValueError(f"Unknown feature: {name}")


importance["channel"] = (
    importance["feature"].map(classify_feature)
)

np.testing.assert_allclose(
    importance.groupby(KEYS)["importance"].sum(),
    np.ones(15),
    rtol=0,
    atol=1e-9
)

feature_summary = (
    importance.groupby(["feature", "channel"])["importance"]
    .agg(
        mean_importance="mean",
        std_importance="std",
        min_importance="min",
        max_importance="max",
        fold_count="count"
    )
    .reset_index()
    .sort_values("mean_importance", ascending=False)
    .reset_index(drop=True)
)

assert len(feature_summary) == 86

assert feature_summary["fold_count"].eq(15).all()

feature_summary["rank"] = np.arange(1, 87)

feature_summary["importance_pct"] = (
    feature_summary["mean_importance"] * 100
)

feature_summary["cumulative_importance_pct"] = (
    feature_summary["importance_pct"].cumsum()
)

np.testing.assert_allclose(
    feature_summary["importance_pct"].sum(),
    100,
    atol=1e-7
)

channel_fold = (
    importance.groupby(KEYS + ["channel"])["importance"]
    .sum()
    .reset_index()
)

assert channel_fold.groupby(KEYS).size().eq(4).all()

channel_summary = (
    channel_fold.groupby("channel")["importance"]
    .agg(
        mean_importance="mean",
        std_importance="std",
        min_importance="min",
        max_importance="max",
        fold_count="count"
    )
    .reset_index()
    .sort_values("mean_importance", ascending=False)
)

channel_summary["importance_pct"] = (
    channel_summary["mean_importance"] * 100
)

print("Feature and channel importance: PASS")


# --------------------------------------------------
# 4. Train-only variance validation
# --------------------------------------------------

excluded_rows = []

for (repeat, fold), group in folds.groupby(KEYS):

    train_ids = group.loc[
        group["outer_role"].eq("train"),
        "sequence_id"
    ]

    X_train = features.loc[train_ids]

    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    X_imputed = imputer.fit_transform(X_train)

    variances = pd.Series(
        np.var(X_imputed, axis=0),
        index=X_train.columns
    )

    zero_variance = set(
        variances[variances.eq(0)].index
    )

    selected = set(
        importance.loc[
            importance["repeat"].eq(repeat)
            & importance["outer_fold"].eq(fold),
            "feature"
        ]
    )

    excluded = set(features.columns) - selected

    assert excluded == zero_variance
    assert len(excluded) == 4

    for name in sorted(excluded):

        excluded_rows.append({
            "repeat": repeat,
            "outer_fold": fold,
            "feature": name,
            "channel": classify_feature(name),
            "train_variance_after_imputation": (
                variances[name]
            ),
            "reason": "zero_variance"
        })

excluded_df = pd.DataFrame(excluded_rows)

assert len(excluded_df) == 60

assert excluded_df.groupby(
    "feature"
).size().eq(15).all()

print("Train-only variance validation: PASS")


# --------------------------------------------------
# 5. Save CSV files
# --------------------------------------------------

for df in [selection, grid_summary, frequency]:

    df["max_depth"] = (
        df["max_depth"].astype(str).replace("-1", "None")
    )

tables = {
    "hyperparameter_selection.csv": selection,
    "hyperparameter_grid_summary.csv": grid_summary,
    "hyperparameter_selection_margins.csv": margins,
    "feature_importance_summary.csv": feature_summary,
    "channel_importance_summary.csv": channel_summary,
    "excluded_features.csv": excluded_df
}

for name, df in tables.items():

    df.to_csv(OUTPUT / name, index=False)

    print(name, df.shape)


# --------------------------------------------------
# 6. Visualization helpers
# --------------------------------------------------

def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        OUTPUT / name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def parameter_label(row):

    return (
        f"Trees={row.n_estimators}, "
        f"Depth={row.max_depth}, "
        f"Leaf={row.min_samples_leaf}"
    )


# --------------------------------------------------
# 7. Hyperparameter selection frequency
# --------------------------------------------------

labels = [
    parameter_label(row)
    for row in frequency.itertuples(index=False)
]

fig, ax = plt.subplots(figsize=(9, 4))

bars = ax.barh(
    labels,
    frequency["selection_count"],
    color="#52789C"
)

ax.bar_label(bars, padding=4)
ax.set_xlim(0, 16)
ax.set_xlabel("Number of outer folds")
ax.set_title("RF Hyperparameter Selection Frequency")
ax.grid(axis="x", alpha=0.2)

save_figure(fig, "hyperparameter_selection.png")


# --------------------------------------------------
# 8. Parameter grid performance
# --------------------------------------------------

plot_grid = grid_summary.sort_values(
    "mean_inner_mae",
    ascending=False
)

labels = [
    parameter_label(row)
    for row in plot_grid.itertuples(index=False)
]

fig, ax = plt.subplots(figsize=(11, 7))

ax.barh(
    labels,
    plot_grid["mean_inner_mae"],
    xerr=plot_grid["std_inner_mae"],
    color="#52789C",
    capsize=3
)

ax.set_xlabel("Mean inner validation MAE")
ax.set_title("RF Hyperparameter Grid Performance")
ax.grid(axis="x", alpha=0.2)

save_figure(fig, "hyperparameter_grid_mae.png")


# --------------------------------------------------
# 9. Top 20 feature importance
# --------------------------------------------------

top20 = feature_summary.head(20).iloc[::-1]

fig, ax = plt.subplots(figsize=(10, 9))

ax.barh(
    top20["feature"],
    top20["importance_pct"],
    xerr=top20["std_importance"] * 100,
    color="#52789C",
    capsize=3
)

ax.set_xlabel("Mean impurity-based importance (%)")
ax.set_title("RF Top 20 Feature Importances")
ax.grid(axis="x", alpha=0.2)

save_figure(fig, "feature_importance_top20.png")


# --------------------------------------------------
# 10. Channel importance
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    channel_summary["channel"],
    channel_summary["importance_pct"],
    color="#52789C"
)

ax.bar_label(bars, fmt="%.2f%%", padding=4)

ax.set_ylim(0, 110)
ax.set_ylabel("Mean importance (%)")
ax.set_title("RF Channel-Level Feature Importance")
ax.grid(axis="y", alpha=0.2)

save_figure(fig, "channel_importance.png")


# --------------------------------------------------
# 11. Cumulative feature importance
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    feature_summary["rank"],
    feature_summary["cumulative_importance_pct"],
    color="#52789C",
    linewidth=2
)

for threshold in [80, 90, 95]:

    ax.axhline(
        threshold,
        linestyle="--",
        alpha=0.4
    )

ax.set_xlabel("Number of ranked features")
ax.set_ylabel("Cumulative importance (%)")
ax.set_ylim(0, 105)
ax.set_title("RF Cumulative Feature Importance")
ax.grid(alpha=0.2)

save_figure(fig, "cumulative_feature_importance.png")


# --------------------------------------------------
# 12. Final output validation
# --------------------------------------------------

assert len(list(OUTPUT.glob("*.csv"))) == 6
assert len(list(OUTPUT.glob("*.png"))) == 5

for path in OUTPUT.iterdir():

    assert path.stat().st_size > 0

print("\n--- CHANNEL IMPORTANCE ---")

print(channel_summary.to_string(index=False))

print("\n--- TOP 10 FEATURES ---")

print(feature_summary.head(10).to_string(index=False))

print("\n--- SELECTION MARGINS ---")

print(margins["selection_margin"].describe())

print("\nRF FULL-GRID ANALYSIS: PASS")
