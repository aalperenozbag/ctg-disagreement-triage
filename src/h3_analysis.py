"""H3 analysis infrastructure for signal missingness and disagreement.

Uses official targets, group-aware folds and fixed outer-test predictions.
No model training is performed by this module.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.stage7_table import reference, validate
from src.stage7_xgb import verify_input_hashes


ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data/processed/features.csv"
TARGETS_PATH = ROOT / "results/targets.csv"
FOLDS_PATH = ROOT / "results/folds.csv"

OUTPUT_PATH = ROOT / "reports/h3_analysis"

READERS = ("doctor1", "doctor2", "doctor3")

TARGETS = (
    "D_SD",
    "D_B_doctor1",
    "D_B_doctor2",
    "D_B_doctor3",
)

MISSINGNESS_COLUMN = "fhr_missing_ratio"

GROUP_NAMES = ("Low", "Medium", "High")

N_BOOTSTRAP = 2000
SEED = 42
CONFIDENCE = 0.95


def require(condition, message):
    """Raise an explicit validation error."""
    if not condition:
        raise ValueError(message)


def target_for_reader(reader=""):
    """Return the official disagreement target."""
    require(
        reader in ("", *READERS),
        f"Unsupported reader: {reader}",
    )

    return f"D_B_{reader}" if reader else "D_SD"


def load_h3_inputs():
    """Load and validate the official H3 input tables."""

    verify_input_hashes()

    features = pd.read_csv(FEATURES_PATH)
    targets = pd.read_csv(TARGETS_PATH)
    folds = pd.read_csv(FOLDS_PATH)

    require(len(features) == 3701, "Wrong feature row count")
    require(len(targets) == 3701, "Wrong target row count")
    require(len(folds) == 55515, "Wrong fold row count")

    require(
        features.sequence_id.is_unique,
        "Duplicate feature sequence IDs",
    )

    require(
        targets.sequence_id.is_unique,
        "Duplicate target sequence IDs",
    )

    require(
        set(features.sequence_id) == set(targets.sequence_id),
        "Feature and target IDs differ",
    )

    require(
        set(folds.sequence_id) == set(targets.sequence_id),
        "Fold and target IDs differ",
    )

    quality = features[
        ["sequence_id", MISSINGNESS_COLUMN]
    ].copy()

    ratios = quality[MISSINGNESS_COLUMN]

    require(
        np.isfinite(ratios).all(),
        "Nonfinite FHR missingness",
    )

    require(
        ratios.between(0, 1).all(),
        "FHR missingness outside [0, 1]",
    )

    require(
        np.isfinite(targets[list(TARGETS)]).all().all(),
        "Nonfinite disagreement targets",
    )

    require(
        targets[list(TARGETS)].ge(0).all().all(),
        "Negative disagreement targets",
    )

    require(
        targets.source_record_group.notna().all(),
        "Missing source group",
    )

    require(
        targets.source_record_group.nunique() == 1357,
        "Wrong source group count",
    )

    segment = targets.merge(
        quality,
        on="sequence_id",
        how="inner",
        validate="one_to_one",
    )

    require(len(segment) == 3701, "Incomplete merge")

    require(
        set(folds.repeat) == {1, 2, 3},
        "Unexpected repeat IDs",
    )

    require(
        set(folds.outer_fold) == {1, 2, 3, 4, 5},
        "Unexpected outer fold IDs",
    )

    require(
        set(folds.outer_role) == {"train", "test"},
        "Unexpected outer roles",
    )

    group_map = targets.set_index(
        "sequence_id"
    ).source_record_group

    require(
        folds.sequence_id.map(group_map).eq(
            folds.source_record_group
        ).all(),
        "Source group mismatch",
    )

    fold_count = 0

    for (_, _), part in folds.groupby(
        ["repeat", "outer_fold"]
    ):
        require(
            len(part) == 3701
            and part.sequence_id.is_unique,
            "Incomplete or duplicate outer partition",
        )

        train = part[part.outer_role.eq("train")]
        test = part[part.outer_role.eq("test")]

        require(
            not train.empty and not test.empty,
            "Empty outer partition",
        )

        require(
            not set(train.source_record_group)
            & set(test.source_record_group),
            "Outer source-group leakage",
        )

        fold_count += 1

    require(fold_count == 15, "Wrong outer fold count")

    outer_test = folds[folds.outer_role.eq("test")]

    require(
        len(outer_test) == 11103,
        "Wrong outer-test row count",
    )

    require(
        not outer_test.duplicated(
            ["repeat", "sequence_id"]
        ).any(),
        "Duplicate outer-test segment",
    )

    require(
        outer_test.groupby("sequence_id")
        .repeat.nunique().eq(3).all(),
        "Incomplete repeat coverage",
    )

    return segment, folds


def validate_h3_predictions(predictions, segment, folds, reader=""):
    """Validate a single regression model and rotation."""

    target = target_for_reader(reader)

    require(
        not predictions.empty,
        "Empty prediction table",
    )

    require(
        predictions.model.nunique() == 1,
        "Expected one model",
    )

    require(
        not predictions.model.eq("Logistic").any(),
        "H3 regression errors require continuous predictions",
    )

    require(
        predictions.target.eq(target).all(),
        "Wrong disagreement target",
    )

    expected = reference(folds, segment, reader)

    checked = validate(
        predictions.copy(),
        expected,
        reader,
    )

    np.testing.assert_allclose(
        checked.y_true,
        expected.y_true,
        atol=1e-10,
        rtol=0,
    )

    require(
        len(checked) == 11103,
        "Incomplete held-out predictions",
    )

    return checked


def fit_missingness_thresholds(values):
    """Estimate tertile thresholds without splitting tied values."""

    values = np.asarray(values, dtype=float)

    require(
        values.ndim == 1 and values.size > 0,
        "Expected nonempty one-dimensional missingness values",
    )

    require(
        np.isfinite(values).all(),
        "Nonfinite missingness values",
    )

    require(
        ((values >= 0) & (values <= 1)).all(),
        "Missingness outside [0, 1]",
    )

    lower, upper = np.quantile(
        values,
        [1 / 3, 2 / 3],
        method="linear",
    )

    return float(lower), float(upper)


def assign_missingness_groups(values, lower, upper):
    """Assign Low, Medium and High using fixed thresholds."""

    values = np.asarray(values, dtype=float)

    require(
        values.ndim == 1,
        "Expected one-dimensional missingness values",
    )

    require(
        np.isfinite(values).all(),
        "Nonfinite missingness values",
    )

    require(
        ((values >= 0) & (values <= 1)).all(),
        "Missingness outside [0, 1]",
    )

    require(
        0 <= lower <= upper <= 1,
        "Invalid missingness thresholds",
    )

    return np.select(
        [
            values <= lower,
            values <= upper,
        ],
        [
            "Low",
            "Medium",
        ],
        default="High",
    )


def build_descriptive_strata(segment):
    """Create fixed full-dataset descriptive missingness strata."""

    require(
        segment.sequence_id.is_unique,
        "Duplicate segment IDs",
    )

    out = segment.copy()

    lower, upper = fit_missingness_thresholds(
        out[MISSINGNESS_COLUMN]
    )

    out["missingness_group"] = assign_missingness_groups(
        out[MISSINGNESS_COLUMN],
        lower,
        upper,
    )

    out["threshold_scope"] = "full_dataset_descriptive"

    thresholds = pd.DataFrame([{
        "channel": "FHR",
        "threshold_scope": "full_dataset_descriptive",
        "lower_threshold": lower,
        "upper_threshold": upper,
        "fit_segment_count": len(out),
    }])

    return out, thresholds


def build_train_only_strata(segment, folds):
    """Fit thresholds on outer training data and assign test strata."""

    require(
        segment.sequence_id.is_unique,
        "Duplicate segment IDs",
    )

    quality = segment.set_index(
        "sequence_id"
    )[MISSINGNESS_COLUMN]

    assignments = []
    threshold_records = []

    for (repeat, outer_fold), part in folds.groupby(
        ["repeat", "outer_fold"],
        sort=True,
    ):

        train = part[
            part.outer_role.eq("train")
        ]

        test = part[
            part.outer_role.eq("test")
        ].copy()

        require(
            not train.empty and not test.empty,
            "Empty outer partition",
        )

        require(
            not set(train.sequence_id)
            & set(test.sequence_id),
            "Train/test segment overlap",
        )

        require(
            not set(train.source_record_group)
            & set(test.source_record_group),
            "Train/test source-group overlap",
        )

        train_values = train.sequence_id.map(quality)

        lower, upper = fit_missingness_thresholds(
            train_values
        )

        test[MISSINGNESS_COLUMN] = (
            test.sequence_id.map(quality)
        )

        test["missingness_group"] = (
            assign_missingness_groups(
                test[MISSINGNESS_COLUMN],
                lower,
                upper,
            )
        )

        test["threshold_scope"] = "outer_train_only"

        assignments.append(
            test[[
                "sequence_id",
                "source_record_group",
                "repeat",
                "outer_fold",
                "seed",
                MISSINGNESS_COLUMN,
                "missingness_group",
                "threshold_scope",
            ]]
        )

        threshold_records.append({
            "channel": "FHR",
            "threshold_scope": "outer_train_only",
            "repeat": repeat,
            "outer_fold": outer_fold,
            "lower_threshold": lower,
            "upper_threshold": upper,
            "fit_segment_count": len(train),
            "test_segment_count": len(test),
            "fit_source_group_count": (
                train.source_record_group.nunique()
            ),
        })

    out = pd.concat(
        assignments,
        ignore_index=True,
    )

    thresholds = pd.DataFrame(
        threshold_records
    )

    require(
        not out.duplicated(
            ["repeat", "sequence_id"]
        ).any(),
        "Duplicate held-out assignments",
    )

    require(
        len(out) == folds.outer_role.eq("test").sum(),
        "Incomplete held-out assignments",
    )

    return out, thresholds


def build_heldout_errors(
    predictions,
    segment,
    folds,
    reader="",
):
    """Build validated outer-test prediction error records."""

    checked = validate_h3_predictions(
        predictions,
        segment,
        folds,
        reader=reader,
    ).copy()

    require(
        np.isfinite(
            checked[["y_true", "y_pred"]]
        ).all().all(),
        "Nonfinite prediction values",
    )

    descriptive, _ = build_descriptive_strata(
        segment
    )

    heldout, _ = build_train_only_strata(
        segment,
        folds,
    )

    fixed_groups = descriptive[[
        "sequence_id",
        MISSINGNESS_COLUMN,
        "missingness_group",
    ]].rename(columns={
        "missingness_group": "descriptive_group",
    })

    checked = checked.merge(
        fixed_groups,
        on="sequence_id",
        how="left",
        validate="many_to_one",
    )

    keys = [
        "sequence_id",
        "source_record_group",
        "repeat",
        "outer_fold",
        "seed",
    ]

    train_groups = heldout[
        keys + ["missingness_group"]
    ].rename(columns={
        "missingness_group": "train_only_group",
    })

    checked = checked.merge(
        train_groups,
        on=keys,
        how="left",
        validate="one_to_one",
    )

    require(
        len(checked) == 11103,
        "Wrong held-out error row count",
    )

    require(
        checked[[
            "descriptive_group",
            "train_only_group",
            MISSINGNESS_COLUMN,
        ]].notna().all().all(),
        "Missing quality assignments",
    )

    checked["reader"] = checked.reader.fillna("")

    checked["signed_error"] = (
        checked.y_pred - checked.y_true
    )

    checked["absolute_error"] = (
        checked.signed_error.abs()
    )

    checked["squared_error"] = (
        checked.signed_error.pow(2)
    )

    require(
        np.isfinite(checked[[
            "signed_error",
            "absolute_error",
            "squared_error",
        ]]).all().all(),
        "Nonfinite prediction errors",
    )

    return checked


def aggregate_segment_errors(
    errors,
    scope="descriptive",
):
    """Aggregate repeated errors within segment and stratum."""

    require(
        scope in ("descriptive", "train_only"),
        f"Unsupported aggregation scope: {scope}",
    )

    group_column = (
        "descriptive_group"
        if scope == "descriptive"
        else "train_only_group"
    )

    require(
        not errors.duplicated([
            "scenario",
            "reader",
            "model",
            "sequence_id",
            "repeat",
        ]).any(),
        "Duplicate repeated predictions",
    )

    keys = [
        "scenario",
        "reader",
        "model",
        "target",
        "sequence_id",
        "source_record_group",
        group_column,
    ]

    out = errors.groupby(
        keys,
        sort=True,
        dropna=False,
    ).agg(
        fhr_missing_ratio=(
            MISSINGNESS_COLUMN, "first"
        ),
        y_true=("y_true", "first"),
        mean_prediction=("y_pred", "mean"),
        mean_signed_error=("signed_error", "mean"),
        segment_mae=("absolute_error", "mean"),
        segment_mse=("squared_error", "mean"),
        repeat_count=("repeat", "nunique"),
        prediction_count=("repeat", "size"),
    ).reset_index()

    out = out.rename(columns={
        group_column: "missingness_group",
    })

    out["segment_rmse"] = np.sqrt(
        out.segment_mse
    )

    out["threshold_scope"] = (
        "full_dataset_descriptive"
        if scope == "descriptive"
        else "outer_train_only"
    )

    require(
        out.prediction_count.sum() == len(errors),
        "Prediction count changed during aggregation",
    )

    require(
        out.repeat_count.eq(
            out.prediction_count
        ).all(),
        "Duplicate repeats within segment-stratum",
    )

    require(
        out.repeat_count.between(1, 3).all(),
        "Invalid repeat count",
    )

    if scope == "descriptive":

        require(
            out.repeat_count.eq(3).all(),
            "Incomplete descriptive repeat coverage",
        )

    return out


def benjamini_hochberg(p_values):
    """Adjust a predefined family of valid p-values."""

    p = np.asarray(p_values, dtype=float)

    require(
        p.ndim == 1,
        "Expected one-dimensional p-values",
    )

    require(
        np.isfinite(p).all(),
        "Nonfinite p-values",
    )

    require(
        ((p >= 0) & (p <= 1)).all(),
        "P-values outside [0, 1]",
    )

    if p.size == 0:
        return p.copy()

    order = np.argsort(p, kind="stable")

    ranked = p[order]

    adjusted = (
        ranked * len(p)
        / np.arange(1, len(p) + 1)
    )

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    result = np.empty_like(p)

    result[order] = np.clip(
        adjusted, 0, 1
    )

    return result


def validate_descriptive_sample(
    frame,
    value_column,
):
    """Validate one observation per segment."""

    require(
        not frame.empty,
        "Empty statistical sample",
    )

    require(
        frame.sequence_id.is_unique,
        "Repeated segment observations",
    )

    require(
        frame.source_record_group.notna().all(),
        "Missing source groups",
    )

    require(
        frame.missingness_group.isin(
            GROUP_NAMES
        ).all(),
        "Invalid missingness group",
    )

    require(
        np.isfinite(
            frame[value_column]
        ).all(),
        "Nonfinite statistical values",
    )

    if "threshold_scope" in frame.columns:

        require(
            frame.threshold_scope.eq(
                "full_dataset_descriptive"
            ).all(),
            "Expected fixed descriptive strata",
        )


def summarize_descriptive_groups(
    frame,
    value_column,
):
    """Summarize segment-level outcome distributions."""

    validate_descriptive_sample(
        frame,
        value_column,
    )

    records = []

    for group in GROUP_NAMES:

        part = frame[
            frame.missingness_group.eq(group)
        ]

        values = part[value_column].to_numpy(
            dtype=float
        )

        n = len(values)

        records.append({
            "missingness_group": group,
            "outcome": value_column,
            "n_segments": n,
            "n_source_groups": (
                part.source_record_group.nunique()
            ),
            "mean": (
                float(np.mean(values))
                if n else np.nan
            ),
            "std": (
                float(np.std(values, ddof=1))
                if n > 1 else np.nan
            ),
            "median": (
                float(np.median(values))
                if n else np.nan
            ),
            "q25": (
                float(np.quantile(values, 0.25))
                if n else np.nan
            ),
            "q75": (
                float(np.quantile(values, 0.75))
                if n else np.nan
            ),
            "iqr": (
                float(
                    np.quantile(values, 0.75)
                    - np.quantile(values, 0.25)
                )
                if n else np.nan
            ),
        })

    return pd.DataFrame(records)


def kruskal_wallis_summary(
    frame,
    value_column,
):
    """Run an exploratory segment-level Kruskal-Wallis test."""

    from scipy.stats import kruskal

    validate_descriptive_sample(
        frame,
        value_column,
    )

    groups = [
        frame.loc[
            frame.missingness_group.eq(group),
            value_column,
        ].to_numpy(dtype=float)
        for group in GROUP_NAMES
    ]

    n = sum(len(g) for g in groups)
    k = len(groups)

    result = {
        "outcome": value_column,
        "n_segments": n,
        "n_source_groups": (
            frame.source_record_group.nunique()
        ),
        "n_low": len(groups[0]),
        "n_medium": len(groups[1]),
        "n_high": len(groups[2]),
        "h_statistic": np.nan,
        "p_value": np.nan,
        "epsilon_squared": np.nan,
        "inference_scope": (
            "exploratory_segment_level"
        ),
        "cluster_adjusted": False,
        "status": "ok",
    }

    if any(len(g) < 2 for g in groups):

        result["status"] = (
            "insufficient_group_size"
        )

        return result

    pooled = np.concatenate(groups)

    if np.all(pooled == pooled[0]):

        result["status"] = (
            "constant_outcome"
        )

        return result

    statistic, p_value = kruskal(
        *groups,
        nan_policy="raise",
    )

    epsilon_squared = (
        statistic - k + 1
    ) / (n - k)

    result.update({
        "h_statistic": float(statistic),
        "p_value": float(p_value),
        "epsilon_squared": float(
            np.clip(epsilon_squared, 0, 1)
        ),
    })

    return result


def spearman_summary(
    frame,
    value_column,
):
    """Calculate exploratory segment-level Spearman association."""

    from scipy.stats import spearmanr

    validate_descriptive_sample(
        frame,
        value_column,
    )

    x = frame[MISSINGNESS_COLUMN].to_numpy(
        dtype=float
    )

    y = frame[value_column].to_numpy(
        dtype=float
    )

    require(
        np.isfinite(x).all(),
        "Nonfinite missingness values",
    )

    require(
        ((x >= 0) & (x <= 1)).all(),
        "Missingness outside [0, 1]",
    )

    result = {
        "outcome": value_column,
        "n_segments": len(frame),
        "n_source_groups": (
            frame.source_record_group.nunique()
        ),
        "spearman_rho": np.nan,
        "p_value": np.nan,
        "cluster_adjusted": False,
        "inference_scope": (
            "exploratory_segment_level"
        ),
        "status": "ok",
    }

    if len(x) < 3:

        result["status"] = (
            "insufficient_sample_size"
        )

        return result

    if np.ptp(x) == 0 or np.ptp(y) == 0:

        result["status"] = (
            "constant_input"
        )

        return result

    rho, p_value = spearmanr(
        x,
        y,
        nan_policy="raise",
    )

    result.update({
        "spearman_rho": float(rho),
        "p_value": float(p_value),
    })

    return result


def analyze_descriptive_outcome(
    frame,
    value_column,
    reader="",
    model="",
    outcome_type="true_disagreement",
):
    """Build descriptive statistics and exploratory tests."""

    require(
        outcome_type in (
            "true_disagreement",
            "prediction_error",
        ),
        "Unsupported outcome type",
    )

    target = target_for_reader(reader)

    scenario = "B" if reader else "A"

    if outcome_type == "true_disagreement":

        require(
            value_column == target,
            "Wrong disagreement outcome",
        )

        require(
            model == "",
            "True disagreement must not specify a model",
        )

    else:

        require(
            value_column == "segment_mae",
            "Expected segment-level MAE",
        )

        require(
            isinstance(model, str) and bool(model.strip()),
            "Prediction error requires a model",
        )

        require(
            model != "Logistic",
            "Expected a regression model",
        )

        for column, expected in (
            ("scenario", scenario),
            ("reader", reader),
            ("model", model),
            ("target", target),
        ):

            require(
                column in frame.columns,
                f"Missing metadata: {column}",
            )

            require(
                frame[column].fillna("").eq(expected).all(),
                f"Inconsistent metadata: {column}",
            )

    require(
        "threshold_scope" in frame.columns,
        "Missing threshold scope",
    )

    require(
        frame.threshold_scope.eq(
            "full_dataset_descriptive"
        ).all(),
        "Expected fixed descriptive strata",
    )

    validate_descriptive_sample(
        frame,
        value_column,
    )

    metadata = {
        "scenario": scenario,
        "reader": reader,
        "model": model,
        "target": target,
        "outcome_type": outcome_type,
        "threshold_scope": (
            "full_dataset_descriptive"
        ),
        "hypothesis_family": (
            f"{scenario}_{outcome_type}"
        ),
    }

    groups = summarize_descriptive_groups(
        frame,
        value_column,
    )

    for key, value in metadata.items():

        groups[key] = value

    kw = kruskal_wallis_summary(
        frame,
        value_column,
    )

    spearman = spearman_summary(
        frame,
        value_column,
    )

    tests = pd.DataFrame([
        {
            **metadata,
            **kw,
            "test": "kruskal_wallis",
        },
        {
            **metadata,
            **spearman,
            "test": "spearman",
        },
    ])

    return groups, tests


def adjust_hypothesis_families(tests):
    """Apply BH correction within predefined test families."""

    required = [
        "scenario",
        "reader",
        "model",
        "target",
        "outcome",
        "outcome_type",
        "hypothesis_family",
        "test",
        "p_value",
        "status",
    ]

    require(
        set(required).issubset(tests.columns),
        "Incomplete statistical test schema",
    )

    out = tests.copy().reset_index(drop=True)

    identity = [
        "scenario",
        "reader",
        "model",
        "target",
        "outcome",
        "outcome_type",
        "test",
    ]

    require(
        not out.duplicated(identity).any(),
        "Duplicate statistical hypotheses",
    )

    expected_family = (
        out.scenario + "_" + out.outcome_type
    )

    require(
        out.hypothesis_family.eq(
            expected_family
        ).all(),
        "Invalid hypothesis family",
    )

    valid = out.status.eq("ok")

    require(
        np.isfinite(
            out.loc[valid, "p_value"]
        ).all(),
        "Valid tests contain nonfinite p-values",
    )

    require(
        out.loc[~valid, "p_value"].isna().all(),
        "Undefined tests must have missing p-values",
    )

    out["p_adjusted_bh"] = np.nan
    out["family_size"] = 0
    out["family_valid_tests"] = 0

    for _, part in out.groupby([
        "hypothesis_family",
        "test",
    ], sort=True):

        indices = part.index

        valid_indices = part.index[
            part.status.eq("ok")
        ]

        out.loc[
            indices, "family_size"
        ] = len(part)

        out.loc[
            indices, "family_valid_tests"
        ] = len(valid_indices)

        if len(valid_indices):

            # Keep the predefined family size even
            # when some hypotheses are undefined.
            p = np.ones(len(part), dtype=float)

            mask = part.status.eq("ok").to_numpy()

            p[mask] = part.loc[
                part.status.eq("ok"), "p_value"
            ].to_numpy(dtype=float)

            adjusted = benjamini_hochberg(p)

            out.loc[
                valid_indices, "p_adjusted_bh"
            ] = adjusted[mask]

    return out


def make_source_group_draws(
    source_groups,
    n_bootstrap=2000,
    seed=42,
):
    """Sample complete source groups with replacement."""

    groups = pd.Series(source_groups)

    require(
        not groups.empty,
        "Empty source-group population",
    )

    require(
        groups.notna().all(),
        "Missing source-group identifiers",
    )

    require(
        isinstance(n_bootstrap, (int, np.integer))
        and not isinstance(n_bootstrap, bool)
        and n_bootstrap > 0,
        "Invalid bootstrap iteration count",
    )

    require(
        isinstance(seed, (int, np.integer))
        and not isinstance(seed, bool)
        and seed >= 0,
        "Invalid bootstrap seed",
    )

    unique_groups = np.asarray(
        sorted(groups.unique())
    )

    n_groups = len(unique_groups)

    require(
        n_groups >= 2,
        "At least two source groups required",
    )

    rng = np.random.default_rng(seed)

    draws = np.empty(
        (n_bootstrap, n_groups),
        dtype=np.int32,
    )

    for iteration in range(n_bootstrap):

        sampled = rng.integers(
            0,
            n_groups,
            size=n_groups,
        )

        draws[iteration] = np.bincount(
            sampled,
            minlength=n_groups,
        )

    require(
        (draws >= 0).all(),
        "Negative bootstrap multiplicities",
    )

    require(
        (draws.sum(axis=1) == n_groups).all(),
        "Invalid bootstrap sample size",
    )

    return unique_groups, draws


def source_group_row_weights(
    source_groups,
    unique_groups,
    multiplicities,
):
    """Assign identical multiplicities to rows of a group."""

    groups = pd.Series(source_groups)

    unique_groups = pd.Index(unique_groups)

    weights = np.asarray(multiplicities)

    require(
        not groups.empty,
        "Empty row population",
    )

    require(
        groups.notna().all(),
        "Missing source groups",
    )

    require(
        unique_groups.is_unique,
        "Duplicate bootstrap source groups",
    )

    require(
        not unique_groups.hasnans,
        "Missing bootstrap group identifiers",
    )

    require(
        weights.ndim == 1
        and len(weights) == len(unique_groups),
        "Invalid bootstrap weight shape",
    )

    require(
        np.issubdtype(weights.dtype, np.integer),
        "Expected integer multiplicities",
    )

    require(
        (weights >= 0).all(),
        "Negative bootstrap weights",
    )

    require(
        weights.sum() == len(unique_groups),
        "Invalid total multiplicity",
    )

    indices = unique_groups.get_indexer(
        groups
    )

    require(
        (indices >= 0).all(),
        "Unknown source-group identifier",
    )

    return weights[indices]


def bootstrap_percentile_interval(
    estimates,
    confidence=0.95,
    min_valid_fraction=0.95,
):
    """Summarize valid bootstrap estimates."""

    values = np.asarray(
        estimates,
        dtype=float,
    )

    require(
        values.ndim == 1 and values.size > 0,
        "Invalid bootstrap estimate array",
    )

    require(
        0 < confidence < 1,
        "Invalid confidence level",
    )

    require(
        0 < min_valid_fraction <= 1,
        "Invalid minimum valid fraction",
    )

    valid = values[np.isfinite(values)]

    n_total = len(values)
    n_valid = len(valid)

    valid_fraction = n_valid / n_total

    result = {
        "n_bootstrap": n_total,
        "n_valid": n_valid,
        "valid_fraction": valid_fraction,
        "confidence": confidence,
        "ci_lower": np.nan,
        "ci_upper": np.nan,
        "bootstrap_mean": np.nan,
        "bootstrap_std": np.nan,
        "status": "ok",
    }

    if (
        n_valid < 2
        or valid_fraction < min_valid_fraction
    ):

        result["status"] = (
            "insufficient_valid_draws"
        )

        return result

    alpha = 1 - confidence

    lower, upper = np.quantile(
        valid,
        [alpha / 2, 1 - alpha / 2],
        method="linear",
    )

    result.update({
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "bootstrap_mean": float(np.mean(valid)),
        "bootstrap_std": float(
            np.std(valid, ddof=1)
        ),
    })

    return result


def bootstrap_descriptive_contrasts(
    frame,
    value_column,
    n_bootstrap=2000,
    seed=42,
    confidence=0.95,
    min_valid_fraction=0.95,
):
    """Bootstrap segment-weighted means and paired stratum contrasts."""

    validate_descriptive_sample(frame, value_column)

    groups, draws = make_source_group_draws(
        frame.source_record_group,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    source_indices = pd.Index(groups).get_indexer(
        frame.source_record_group
    )

    require(
        (source_indices >= 0).all(),
        "Unknown source group",
    )

    values = frame[value_column].to_numpy(dtype=float)
    strata = frame.missingness_group.to_numpy()

    n_groups = len(groups)

    sums = np.zeros((n_groups, 3), dtype=float)
    counts = np.zeros((n_groups, 3), dtype=np.int64)

    for j, stratum in enumerate(GROUP_NAMES):

        mask = strata == stratum

        sums[:, j] = np.bincount(
            source_indices[mask],
            weights=values[mask],
            minlength=n_groups,
        )

        counts[:, j] = np.bincount(
            source_indices[mask],
            minlength=n_groups,
        )

    require(
        counts.sum() == len(frame),
        "Incorrect source-group aggregation",
    )

    original_sums = sums.sum(axis=0)
    original_counts = counts.sum(axis=0)

    point_means = np.full(3, np.nan)

    np.divide(
        original_sums,
        original_counts,
        out=point_means,
        where=original_counts > 0,
    )

    bootstrap_sums = np.einsum(
        "ij,jk->ik",
        draws,
        sums,
        dtype=np.float64,
        optimize=False,
    )

    require(
        np.isfinite(bootstrap_sums).all(),
        "Nonfinite bootstrap weighted sums",
    )
    bootstrap_counts = draws @ counts

    bootstrap_means = np.full(
        (n_bootstrap, 3), np.nan
    )

    np.divide(
        bootstrap_sums,
        bootstrap_counts,
        out=bootstrap_means,
        where=bootstrap_counts > 0,
    )

    specifications = [
        ("Low_mean", 0, None),
        ("Medium_mean", 1, None),
        ("High_mean", 2, None),
        ("Medium_minus_Low", 1, 0),
        ("High_minus_Low", 2, 0),
        ("High_minus_Medium", 2, 1),
    ]

    records = []
    distributions = {}

    for name, left, right in specifications:

        if right is None:
            point = point_means[left]
            estimates = bootstrap_means[:, left].copy()

        else:
            point = point_means[left] - point_means[right]

            estimates = (
                bootstrap_means[:, left]
                - bootstrap_means[:, right]
            )

        interval = bootstrap_percentile_interval(
            estimates,
            confidence=confidence,
            min_valid_fraction=min_valid_fraction,
        )

        records.append({
            "outcome": value_column,
            "statistic": name,
            "point_estimate": float(point),
            "n_segments": len(frame),
            "n_source_groups": n_groups,
            "bootstrap_seed": seed,
            "sampling_unit": "source_record_group",
            "weighting": "equal_segment",
            "threshold_scope": "full_dataset_descriptive",
            "thresholds_refitted": False,
            "cluster_adjusted": True,
            **interval,
        })

        distributions[name] = estimates

    return pd.DataFrame(records), pd.DataFrame(distributions)


def bootstrap_train_only_contrasts(
    frame,
    n_bootstrap=2000,
    seed=42,
    confidence=0.95,
    min_valid_fraction=0.95,
):
    """Bootstrap prediction-weighted train-only stratum errors."""

    required = {
        "scenario",
        "reader",
        "model",
        "target",
        "sequence_id",
        "source_record_group",
        "missingness_group",
        "segment_mae",
        "prediction_count",
        "repeat_count",
        "threshold_scope",
    }

    require(
        required.issubset(frame.columns),
        "Incomplete train-only schema",
    )

    require(
        not frame.empty,
        "Empty train-only sample",
    )

    for column in ("scenario", "reader", "model", "target"):

        require(
            frame[column].fillna("").nunique() == 1,
            f"Mixed experiment metadata: {column}",
        )

    require(
        frame.threshold_scope.eq(
            "outer_train_only"
        ).all(),
        "Expected train-only strata",
    )

    require(
        frame.sequence_id.notna().all(),
        "Missing segment identifiers",
    )

    require(
        frame.source_record_group.notna().all(),
        "Missing source groups",
    )

    require(
        frame.missingness_group.isin(GROUP_NAMES).all(),
        "Invalid missingness group",
    )

    require(
        not frame.duplicated([
            "sequence_id",
            "missingness_group",
        ]).any(),
        "Duplicate segment-stratum rows",
    )

    require(
        frame.groupby(
            "sequence_id"
        ).source_record_group.nunique().eq(1).all(),
        "Inconsistent source-group mapping",
    )

    values = frame.segment_mae.to_numpy(dtype=float)

    require(
        np.isfinite(values).all()
        and (values >= 0).all(),
        "Invalid segment MAE",
    )

    weights = frame.prediction_count.to_numpy()

    require(
        np.issubdtype(weights.dtype, np.integer),
        "Expected integer prediction counts",
    )

    require(
        ((weights >= 1) & (weights <= 3)).all(),
        "Invalid prediction counts",
    )

    require(
        frame.repeat_count.eq(
            frame.prediction_count
        ).all(),
        "Repeat count mismatch",
    )

    require(
        frame.groupby(
            "sequence_id"
        ).prediction_count.sum().eq(3).all(),
        "Incomplete segment repeat coverage",
    )

    groups, draws = make_source_group_draws(
        frame.source_record_group,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    source_indices = pd.Index(groups).get_indexer(
        frame.source_record_group
    )

    require(
        (source_indices >= 0).all(),
        "Unknown source group",
    )

    strata = frame.missingness_group.to_numpy()

    n_groups = len(groups)

    sums = np.zeros((n_groups, 3), dtype=float)
    counts = np.zeros((n_groups, 3), dtype=np.int64)

    for j, stratum in enumerate(GROUP_NAMES):

        mask = strata == stratum

        np.add.at(
            sums[:, j],
            source_indices[mask],
            values[mask] * weights[mask],
        )

        np.add.at(
            counts[:, j],
            source_indices[mask],
            weights[mask],
        )

    require(
        counts.sum() == weights.sum(),
        "Prediction weight preservation failed",
    )

    original_sums = sums.sum(axis=0)
    original_counts = counts.sum(axis=0)

    point_means = np.full(3, np.nan)

    np.divide(
        original_sums,
        original_counts,
        out=point_means,
        where=original_counts > 0,
    )

    bootstrap_sums = np.einsum(
        "ij,jk->ik",
        draws,
        sums,
        dtype=np.float64,
        optimize=False,
    )

    require(
        np.isfinite(bootstrap_sums).all(),
        "Nonfinite bootstrap weighted sums",
    )
    bootstrap_counts = draws @ counts

    bootstrap_means = np.full(
        (n_bootstrap, 3), np.nan
    )

    np.divide(
        bootstrap_sums,
        bootstrap_counts,
        out=bootstrap_means,
        where=bootstrap_counts > 0,
    )

    specifications = [
        ("Low_mean", 0, None),
        ("Medium_mean", 1, None),
        ("High_mean", 2, None),
        ("Medium_minus_Low", 1, 0),
        ("High_minus_Low", 2, 0),
        ("High_minus_Medium", 2, 1),
    ]

    records = []
    distributions = {}

    for name, left, right in specifications:

        if right is None:

            point = point_means[left]
            estimates = bootstrap_means[:, left].copy()

        else:

            point = point_means[left] - point_means[right]

            estimates = (
                bootstrap_means[:, left]
                - bootstrap_means[:, right]
            )

        interval = bootstrap_percentile_interval(
            estimates,
            confidence=confidence,
            min_valid_fraction=min_valid_fraction,
        )

        records.append({
            "scenario": frame.scenario.iloc[0],
            "reader": frame.reader.fillna("").iloc[0],
            "model": frame.model.iloc[0],
            "target": frame.target.iloc[0],
            "outcome": "segment_mae",
            "statistic": name,
            "point_estimate": float(point),
            "n_segments": frame.sequence_id.nunique(),
            "n_segment_stratum_rows": len(frame),
            "n_predictions": int(weights.sum()),
            "n_source_groups": n_groups,
            "bootstrap_seed": seed,
            "sampling_unit": "source_record_group",
            "weighting": "equal_heldout_prediction",
            "threshold_scope": "outer_train_only",
            "thresholds_refitted": False,
            "cluster_adjusted": True,
            **interval,
        })

        distributions[name] = estimates

    return pd.DataFrame(records), pd.DataFrame(distributions)
