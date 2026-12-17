"""Channel ablation input preparation for CTG models."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT / "config/feasibility.json"

CHANNELS = ("fhr", "ua", "afm")

ABLATION_CHANNELS = {
    "fhr_only": ("fhr",),
    "fhr_ua": ("fhr", "ua"),
    "full": ("fhr", "ua", "afm"),
}

EXPECTED_FEATURE_COUNTS = {
    "fhr_only": 54,
    "fhr_ua": 84,
    "full": 90,
}

EXPECTED_CATEGORY_COUNTS = {
    "fhr": 54,
    "ua": 26,
    "afm": 6,
    "cross": 4,
}

KNOWN_READER_COLUMN = "known_reader_score"

CROSS_CHANNEL_FEATURES = frozenset({
    "fhr_ua_valid_pair_count",
    "fhr_ua_correlation",
    "fhr_ua_coincident_dec_count",
    "fhr_ua_coincident_dec_ratio",
})


def require(condition, message):

    if not condition:
        raise ValueError(message)


def validate_ablation(ablation):

    require(
        isinstance(ablation, str)
        and ablation in ABLATION_CHANNELS,
        f"Invalid ablation condition: {ablation}",
    )

    return ablation


def feature_category(column):

    require(
        isinstance(column, str),
        "Feature name must be a string",
    )

    if column in CROSS_CHANNEL_FEATURES:
        return "cross"

    require(
        not column.startswith("fhr_ua_"),
        f"Unknown cross-channel feature: {column}",
    )

    for channel in CHANNELS:

        if column.startswith(f"{channel}_"):
            return channel

    raise ValueError(
        f"Unknown signal feature: {column}"
    )


def load_official_feature_columns():

    config = json.loads(
        CONFIG_PATH.read_text()
    )

    columns = config["feature_columns"]

    require(
        len(columns) == 90,
        "Expected 90 official signal features",
    )

    require(
        len(set(columns)) == 90,
        "Duplicate official feature names",
    )

    counts = {
        name: 0
        for name in EXPECTED_CATEGORY_COUNTS
    }

    for column in columns:

        counts[feature_category(column)] += 1

    require(
        counts == EXPECTED_CATEGORY_COUNTS,
        f"Unexpected feature inventory: {counts}",
    )

    require(
        CROSS_CHANNEL_FEATURES.issubset(columns),
        "Missing cross-channel features",
    )

    return tuple(columns)


def feature_dependencies(column):

    official = load_official_feature_columns()

    require(
        column in official,
        f"Feature is not in official schema: {column}",
    )

    category = feature_category(column)

    if category == "cross":
        return frozenset(("fhr", "ua"))

    return frozenset((category,))


def ablation_feature_columns(
    ablation,
    scenario="A",
):

    validate_ablation(ablation)

    require(
        scenario in ("A", "B"),
        f"Invalid scenario: {scenario}",
    )

    active = set(
        ABLATION_CHANNELS[ablation]
    )

    selected = []

    for column in load_official_feature_columns():

        category = feature_category(column)

        dependencies = (
            {"fhr", "ua"}
            if category == "cross"
            else {category}
        )

        if dependencies.issubset(active):
            selected.append(column)

    require(
        len(selected)
        == EXPECTED_FEATURE_COUNTS[ablation],
        "Unexpected ablation feature count",
    )

    if scenario == "B":
        selected.append(KNOWN_READER_COLUMN)

    return tuple(selected)


def select_ablation_features(
    X,
    ablation,
    scenario="A",
):

    require(
        isinstance(X, pd.DataFrame),
        "Expected a pandas DataFrame",
    )

    require(
        len(X) > 0,
        "Empty feature table",
    )

    require(
        X.index.is_unique,
        "Duplicate feature index",
    )

    require(
        X.columns.is_unique,
        "Duplicate feature columns",
    )

    expected = ablation_feature_columns(
        "full",
        scenario,
    )

    require(
        set(X.columns) == set(expected),
        "Input does not match official model schema",
    )

    selected = ablation_feature_columns(
        ablation,
        scenario,
    )

    output = X.loc[:, list(selected)].copy()

    require(
        all(
            pd.api.types.is_numeric_dtype(dtype)
            for dtype in output.dtypes
        ),
        "Non-numeric model features",
    )

    require(
        not np.isinf(
            output.to_numpy(dtype=float)
        ).any(),
        "Infinite feature values",
    )

    if scenario == "B":

        require(
            np.isfinite(
                output[KNOWN_READER_COLUMN]
                .to_numpy(dtype=float)
            ).all(),
            "Non-finite known reader score",
        )

    return output


def channel_mask(ablation):

    validate_ablation(ablation)

    active = ABLATION_CHANNELS[ablation]

    return tuple(
        int(channel in active)
        for channel in CHANNELS
    )


def mask_normalized_signals(
    X,
    ablation,
):
    """Mask excluded channels after normalization."""

    validate_ablation(ablation)

    values = np.asarray(X)

    require(
        values.ndim == 3,
        "Expected segment-channel-time tensor",
    )

    require(
        values.shape[0] > 0
        and values.shape[1] == 3
        and values.shape[2] > 0,
        "Invalid signal tensor shape",
    )

    require(
        np.issubdtype(
            values.dtype,
            np.floating,
        ),
        "Expected floating-point normalized signals",
    )

    require(
        np.isfinite(values).all(),
        "Signals must be finite after normalization",
    )

    require(
        np.isin(
            values[:, 2, :],
            (0.0, 1.0),
        ).all(),
        "AFM must be an availability mask",
    )

    output = values.copy()

    for index, enabled in enumerate(
        channel_mask(ablation)
    ):

        if not enabled:
            output[:, index, :] = 0.0

    return output


READERS = ("doctor1", "doctor2", "doctor3")

ABLATION_MODELS = ("RF", "CNN")

ABLATION_OUTPUT_ROOT = (
    ROOT / "results/channel_ablation"
)


def validate_experiment_identity(
    model,
    ablation,
    scenario="A",
    reader="",
    target="D_SD",
):

    require(
        model in ABLATION_MODELS,
        f"Unsupported ablation model: {model}",
    )

    validate_ablation(ablation)

    require(
        scenario in ("A", "B"),
        f"Invalid scenario: {scenario}",
    )

    if scenario == "A":

        require(
            reader == "",
            "Scenario A must not specify a reader",
        )

        require(
            target == "D_SD",
            "Invalid Scenario A target",
        )

    else:

        require(
            reader in READERS,
            "Scenario B requires a valid reader",
        )

        require(
            target == f"D_B_{reader}",
            "Invalid Scenario B target",
        )


def ablation_manifest_settings(
    model,
    ablation,
    scenario="A",
    reader="",
    target="D_SD",
):

    validate_experiment_identity(
        model,
        ablation,
        scenario,
        reader,
        target,
    )

    active = ABLATION_CHANNELS[ablation]

    settings = {
        "ablation": ablation,
        "active_channels": list(active),
        "excluded_channels": [
            channel
            for channel in CHANNELS
            if channel not in active
        ],
        "channel_mask": list(
            channel_mask(ablation)
        ),
        "known_reader_score": scenario == "B",
    }

    if model == "RF":

        columns = ablation_feature_columns(
            ablation,
            scenario,
        )

        settings.update({
            "feature_count": len(columns),
            "feature_columns": list(columns),
            "ablation_method": "feature_selection",
        })

    else:

        settings.update({
            "input_channel_count": 3,
            "ablation_method": "zero_masking",
            "masking_stage": "post_normalization",
            "afm_representation": "availability_mask",
        })

    return settings


def ablation_experiment_id(
    model,
    ablation,
    scenario="A",
    reader="",
    target="D_SD",
):

    validate_experiment_identity(
        model,
        ablation,
        scenario,
        reader,
        target,
    )

    parts = [
        model.lower(),
        f"scenario-{scenario.lower()}",
    ]

    if reader:
        parts.append(reader)

    parts.append(ablation)

    return "-".join(parts)


def ablation_output_path(
    model,
    ablation,
    scenario="A",
    reader="",
    target="D_SD",
    output_root=None,
):

    root = (
        ABLATION_OUTPUT_ROOT
        if output_root is None
        else Path(output_root)
    )

    return root / ablation_experiment_id(
        model,
        ablation,
        scenario,
        reader,
        target,
    )
