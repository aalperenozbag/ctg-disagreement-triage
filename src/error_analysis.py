"""Held-out review-budget error analysis infrastructure.

Errors describe disagreement-based review selection,
not clinical diagnosis or fetal health outcomes.
"""

import numpy as np
import pandas as pd

from .budget_metrics import (
    BUDGETS,
    budget_to_k,
    top_k_indices,
)

from .h3_analysis import (
    require,
    validate_h3_predictions,
)


ERROR_TYPES = (
    "true_positive",
    "missed_high",
    "false_alarm",
    "true_negative",
)

FOLD_KEYS = [
    "repeat",
    "outer_fold",
]

IDENTITY_KEYS = [
    "scenario",
    "reader",
    "model",
    "target",
]

SEGMENT_KEYS = [
    *IDENTITY_KEYS,
    "sequence_id",
    "source_record_group",
    "budget_pct",
]


def classify_fold_errors(part, budget_pct):
    """Classify review decisions within one outer test fold."""

    require(
        budget_pct in BUDGETS,
        "Unsupported review budget",
    )

    require(
        not part.empty,
        "Empty prediction fold",
    )

    required = [
        *IDENTITY_KEYS,
        *FOLD_KEYS,
        "sequence_id",
        "source_record_group",
        "D_high",
        "y_score",
        "y_true",
        "y_pred",
    ]

    require(
        set(required).issubset(part.columns),
        "Missing prediction columns",
    )

    out = part.copy().reset_index(drop=True)

    out["reader"] = out.reader.fillna("")

    require(
        all(
            out[c].nunique(dropna=False) == 1
            for c in IDENTITY_KEYS + FOLD_KEYS
        ),
        "Expected one experiment and outer fold",
    )

    require(
        out.sequence_id.is_unique,
        "Duplicate sequence IDs",
    )

    require(
        out.source_record_group.notna().all(),
        "Missing source group",
    )

    require(
        out.D_high.isin([0, 1]).all(),
        "Invalid D_high labels",
    )

    require(
        np.isfinite(
            out[["y_score", "y_true", "y_pred"]]
        ).all().all(),
        "Nonfinite prediction values",
    )

    n = len(out)

    k = budget_to_k(n, budget_pct)

    order = top_k_indices(
        out.y_score.to_numpy(),
        out.sequence_id.to_numpy(),
        n,
    )

    selected = np.zeros(n, dtype=bool)

    selected[order[:k]] = True

    rank = np.empty(n, dtype=int)

    rank[order] = np.arange(1, n + 1)

    high = out.D_high.to_numpy(dtype=bool)

    out["budget_pct"] = budget_pct
    out["fold_size"] = n
    out["budget_k"] = k
    out["score_rank"] = rank
    out["selected"] = selected

    out["error_type"] = np.select(
        [
            high & selected,
            high & ~selected,
            ~high & selected,
            ~high & ~selected,
        ],
        ERROR_TYPES,
        default="invalid",
    )

    out["signed_error"] = (
        out.y_pred - out.y_true
    )

    out["absolute_error"] = (
        out.signed_error.abs()
    )

    out["missed_high"] = (
        out.error_type.eq("missed_high")
    )

    out["false_alarm"] = (
        out.error_type.eq("false_alarm")
    )

    require(
        int(out.selected.sum()) == k,
        "Incorrect review budget",
    )

    require(
        out.error_type.isin(ERROR_TYPES).all(),
        "Invalid error classification",
    )

    return out


def build_error_records(
    predictions,
    segment,
    folds,
    budget_pct,
    reader="",
):
    """Validate and classify complete held-out predictions."""

    checked = validate_h3_predictions(
        predictions,
        segment,
        folds,
        reader=reader,
    )

    parts = [
        classify_fold_errors(part, budget_pct)
        for _, part in checked.groupby(
            FOLD_KEYS,
            sort=True,
        )
    ]

    require(
        len(parts) == 15,
        "Expected 15 outer test folds",
    )

    out = pd.concat(
        parts,
        ignore_index=True,
    )

    require(
        len(out) == 11103,
        "Incomplete held-out error records",
    )

    require(
        not out.duplicated(
            ["sequence_id", "repeat"]
        ).any(),
        "Duplicate held-out predictions",
    )

    require(
        out.groupby("sequence_id")
        .repeat.nunique().eq(3).all(),
        "Incomplete repeat coverage",
    )

    return out.sort_values(
        ["repeat", "outer_fold", "sequence_id"]
    ).reset_index(drop=True)


def summarize_fold_errors(records):
    """Return fold-level confusion counts and review metrics."""

    rows = []

    keys = [
        *IDENTITY_KEYS,
        "budget_pct",
        *FOLD_KEYS,
    ]

    for key, part in records.groupby(
        keys,
        sort=True,
        dropna=False,
    ):

        counts = (
            part.error_type
            .value_counts()
            .reindex(ERROR_TYPES, fill_value=0)
        )

        tp = int(counts["true_positive"])
        fn = int(counts["missed_high"])
        fp = int(counts["false_alarm"])
        tn = int(counts["true_negative"])

        require(
            tp + fn + fp + tn == len(part),
            "Incomplete confusion counts",
        )

        row = dict(zip(keys, key))

        row.update({
            "n": len(part),
            "k": tp + fp,
            "true_positive": tp,
            "missed_high": fn,
            "false_alarm": fp,
            "true_negative": tn,
            "recall_at_k": (
                tp / (tp + fn)
                if tp + fn else np.nan
            ),
            "precision_at_k": (
                tp / (tp + fp)
                if tp + fp else np.nan
            ),
        })

        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_error_repeats(records):
    """Aggregate repeated review errors by unique segment."""

    require(
        not records.empty,
        "Empty error records",
    )

    require(
        not records.duplicated(
            SEGMENT_KEYS + ["repeat"]
        ).any(),
        "Duplicate repeated error records",
    )

    out = records.groupby(
        SEGMENT_KEYS,
        sort=True,
        dropna=False,
    ).agg(
        repeat_count=("repeat", "nunique"),
        prediction_count=("repeat", "size"),
        high_count=("D_high", "sum"),
        selected_count=("selected", "sum"),
        missed_high_count=("missed_high", "sum"),
        false_alarm_count=("false_alarm", "sum"),
        y_true=("y_true", "first"),
        mean_prediction=("y_pred", "mean"),
        mean_score=("y_score", "mean"),
        mean_signed_error=("signed_error", "mean"),
        segment_mae=("absolute_error", "mean"),
        mean_score_rank=("score_rank", "mean"),
    ).reset_index()

    require(
        out.repeat_count.eq(3).all(),
        "Expected three repeats per segment",
    )

    require(
        out.prediction_count.sum() == len(records),
        "Prediction count changed",
    )

    require(
        out.missed_high_count.le(
            out.high_count
        ).all(),
        "Invalid missed-high count",
    )

    require(
        out.false_alarm_count.le(
            out.selected_count
        ).all(),
        "Invalid false-alarm count",
    )

    out["missed_high_frequency"] = (
        out.missed_high_count / out.repeat_count
    )

    out["false_alarm_frequency"] = (
        out.false_alarm_count / out.repeat_count
    )

    return out


def select_error_examples(
    aggregated,
    n_per_type=20,
    unique_groups=True,
):
    """Select deterministic, repeat-aware error examples."""

    from numbers import Integral

    require(
        isinstance(n_per_type, Integral)
        and not isinstance(n_per_type, bool)
        and n_per_type > 0,
        "Invalid example count",
    )

    require(
        isinstance(unique_groups, bool),
        "Invalid group uniqueness option",
    )

    require(
        not aggregated.empty,
        "Empty segment aggregation",
    )

    keys = [
        *IDENTITY_KEYS,
        "budget_pct",
    ]

    required = [
        *keys,
        "sequence_id",
        "source_record_group",
        "repeat_count",
        "high_count",
        "selected_count",
        "missed_high_count",
        "false_alarm_count",
        "y_true",
        "mean_score_percentile",
    ]

    require(
        set(required).issubset(aggregated.columns),
        "Missing aggregation columns",
    )

    out = aggregated.copy()

    out["reader"] = out.reader.fillna("")

    require(
        all(
            out[c].nunique(dropna=False) == 1
            for c in keys
        ),
        "Expected one experiment and budget",
    )

    require(
        out.sequence_id.is_unique,
        "Duplicate aggregated segment",
    )

    require(
        out.source_record_group.notna().all(),
        "Missing source group",
    )

    require(
        out.repeat_count.eq(3).all(),
        "Incomplete repeat coverage",
    )

    require(
        np.isfinite(
            out[[
                "y_true",
                "mean_score_percentile",
            ]]
        ).all().all(),
        "Nonfinite selection values",
    )

    require(
        out.y_true.ge(0).all(),
        "Negative true disagreement",
    )

    require(
        out.mean_score_percentile
        .between(0, 1).all(),
        "Invalid score percentile",
    )

    for column in (
        "high_count",
        "selected_count",
        "missed_high_count",
        "false_alarm_count",
    ):

        values = out[column]

        require(
            values.between(0, 3).all()
            and values.eq(np.floor(values)).all(),
            "Invalid repeat count",
        )

    require(
        out.missed_high_count.le(
            out.high_count
        ).all(),
        "Invalid missed-high count",
    )

    require(
        out.false_alarm_count.le(
            3 - out.high_count
        ).all(),
        "Invalid false-alarm count",
    )

    require(
        (
            out.high_count
            - out.missed_high_count
            + out.false_alarm_count
        ).eq(out.selected_count).all(),
        "Inconsistent confusion counts",
    )

    parts = []

    for error_type in (
        "missed_high",
        "false_alarm",
    ):

        count_column = f"{error_type}_count"

        candidates = out[
            out[count_column].gt(0)
        ].copy()

        missed = error_type == "missed_high"

        candidates = candidates.sort_values(
            [
                count_column,
                "y_true",
                "mean_score_percentile",
                "sequence_id",
            ],
            ascending=[
                False,
                not missed,
                missed,
                True,
            ],
            kind="stable",
        )

        candidate_count = len(candidates)

        if unique_groups:

            candidates = candidates.drop_duplicates(
                "source_record_group",
                keep="first",
            )

        eligible_count = len(candidates)

        chosen = candidates.head(
            n_per_type
        ).copy()

        chosen["example_type"] = error_type

        chosen["example_rank"] = np.arange(
            1, len(chosen) + 1
        )

        chosen["candidate_count"] = candidate_count
        chosen["eligible_count"] = eligible_count
        chosen["requested_count"] = n_per_type
        chosen["selected_example_count"] = len(chosen)

        chosen["unique_groups"] = unique_groups

        parts.append(chosen)

    return pd.concat(
        parts,
        ignore_index=True,
    )


def aggregate_selection_errors(records):
    """Add comparable within-fold score percentiles."""

    require(
        not records.empty,
        "Empty error records",
    )

    require(
        records.fold_size.ge(1).all(),
        "Invalid fold size",
    )

    require(
        records.score_rank.ge(1).all()
        and records.score_rank.le(
            records.fold_size
        ).all(),
        "Invalid score rank",
    )

    out = records.copy()

    denominator = (
        out.fold_size - 1
    ).clip(lower=1)

    out["score_percentile"] = (
        1.0
        - (out.score_rank - 1)
        / denominator
    )

    aggregated = aggregate_error_repeats(out)

    percentiles = out.groupby(
        SEGMENT_KEYS,
        sort=True,
        dropna=False,
    ).score_percentile.mean().reset_index(
        name="mean_score_percentile"
    )

    return aggregated.merge(
        percentiles,
        on=SEGMENT_KEYS,
        how="left",
        validate="one_to_one",
    )


def build_example_details(
    examples,
    records,
):
    """Recover all three held-out records per example."""

    require(
        not examples.duplicated(
            SEGMENT_KEYS + ["example_type"]
        ).any(),
        "Duplicate error example",
    )

    require(
        not records.duplicated(
            SEGMENT_KEYS + ["repeat"]
        ).any(),
        "Duplicate prediction record",
    )

    require(
        examples.example_type.isin([
            "missed_high",
            "false_alarm",
        ]).all(),
        "Invalid example type",
    )

    columns = [
        *SEGMENT_KEYS,
        "example_type",
        "example_rank",
        "missed_high_count",
        "false_alarm_count",
    ]

    out = examples[columns].merge(
        records,
        on=SEGMENT_KEYS,
        how="left",
        validate="many_to_many",
    )

    require(
        len(out) == 3 * len(examples),
        "Incomplete example details",
    )

    require(
        out.repeat.notna().all(),
        "Missing example prediction",
    )

    for _, part in out.groupby(
        SEGMENT_KEYS + ["example_type"],
        dropna=False,
    ):

        require(
            set(part.repeat) == {1, 2, 3},
            "Wrong example repeat coverage",
        )

        error_type = part.example_type.iloc[0]

        expected = part[
            f"{error_type}_count"
        ].iloc[0]

        require(
            expected > 0
            and part.error_type.eq(
                error_type
            ).sum() == expected,
            "Example error count mismatch",
        )

    return out.sort_values([
        "example_type",
        "example_rank",
        "repeat",
    ]).reset_index(drop=True)


QUALITY_COLUMNS = [
    "fhr_missing_ratio",
    "ua_missing_ratio",
    "afm_missing_ratio",
]


def attach_signal_quality(
    examples,
    features,
):
    """Attach raw missingness features by segment ID."""

    require(
        set([
            "sequence_id",
            *QUALITY_COLUMNS,
        ]).issubset(features.columns),
        "Missing quality columns",
    )

    require(
        features.sequence_id.is_unique,
        "Duplicate quality segment",
    )

    quality = features[
        ["sequence_id", *QUALITY_COLUMNS]
    ].copy()

    for column in QUALITY_COLUMNS:

        require(
            np.isfinite(quality[column]).all()
            and quality[column].between(
                0, 1
            ).all(),
            "Invalid signal missingness",
        )

    out = examples.merge(
        quality,
        on="sequence_id",
        how="left",
        validate="many_to_one",
    )

    require(
        len(out) == len(examples),
        "Example count changed",
    )

    require(
        out[QUALITY_COLUMNS]
        .notna().all().all(),
        "Missing example quality data",
    )

    return out


def load_example_signals(
    examples,
    raw=None,
    sequence_ids=None,
):
    """Match selected examples to raw CTG signal rows."""

    from .cnn_data import (
        load_raw_signals,
        get_signal_rows,
    )

    require(
        (raw is None) == (sequence_ids is None),
        "Provide both raw signals and IDs",
    )

    if raw is None:

        raw, sequence_ids = load_raw_signals()

    require(
        isinstance(raw, np.ndarray)
        and raw.ndim == 3
        and raw.shape[1:] == (3, 1024),
        "Invalid raw signal shape",
    )

    require(
        np.issubdtype(
            raw.dtype,
            np.floating,
        ),
        "Expected floating-point raw signals",
    )

    sequence_ids = pd.Index(sequence_ids)

    require(
        len(sequence_ids) == len(raw)
        and sequence_ids.is_unique
        and not sequence_ids.hasnans,
        "Invalid raw signal IDs",
    )

    require(
        not np.isinf(raw).any(),
        "Infinite raw signal values",
    )

    requested = pd.Index(
        examples.sequence_id.unique()
    )

    selected = get_signal_rows(
        raw,
        sequence_ids,
        requested,
    )

    result = {}

    for seq, signal in zip(
        requested,
        selected,
    ):

        signal = signal.copy()

        availability = np.isfinite(
            signal[2]
        ).astype(np.uint8)

        result[seq] = {
            "fhr": signal[0],
            "ua": signal[1],
            "afm_availability": availability,
            "missing_ratios": (
                np.isnan(signal).mean(axis=1)
            ),
        }

    return result


def missing_signal_runs(values):
    """Return half-open intervals of missing samples."""

    values = np.asarray(values)

    require(
        values.ndim == 1,
        "Expected one-dimensional signal",
    )

    missing = np.isnan(values)

    edges = np.diff(
        np.r_[False, missing, False].astype(int)
    )

    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    return list(zip(starts.tolist(), ends.tolist()))


def validate_plot_signal(signal):
    """Validate raw signals and AFM availability."""

    required = {
        "fhr",
        "ua",
        "afm_availability",
        "missing_ratios",
    }

    require(
        required.issubset(signal),
        "Missing plot signal fields",
    )

    fhr = np.asarray(signal["fhr"])
    ua = np.asarray(signal["ua"])

    afm = np.asarray(
        signal["afm_availability"]
    )

    for values in (fhr, ua, afm):

        require(
            values.shape == (1024,),
            "Invalid plot signal length",
        )

        require(
            not np.isinf(values).any(),
            "Infinite plot signal values",
        )

    require(
        np.isin(afm, [0, 1]).all(),
        "AFM availability must be binary",
    )

    ratios = np.asarray(
        signal["missing_ratios"]
    )

    require(
        ratios.shape == (3,)
        and np.isfinite(ratios).all(),
        "Invalid missingness metadata",
    )

    expected = np.array([
        np.isnan(fhr).mean(),
        np.isnan(ua).mean(),
        (afm == 0).mean(),
    ])

    require(
        np.allclose(
            ratios,
            expected,
            atol=1e-10,
            rtol=0,
        ),
        "Signal missingness mismatch",
    )

    return fhr, ua, afm


def draw_example_signal_axes(
    axes,
    signal,
    sample_rate=1.0,
):
    """Draw raw CTG signals without filling missing gaps."""

    require(
        np.isfinite(sample_rate)
        and sample_rate > 0,
        "Invalid sample rate",
    )

    require(
        len(axes) == 3,
        "Expected three signal axes",
    )

    fhr, ua, afm = validate_plot_signal(signal)

    time = np.arange(1024) / (
        sample_rate * 60.0
    )

    channels = [
        (fhr, "FHR (bpm)", "#2878B5"),
        (ua, "UA (recorded units)", "#D28E35"),
    ]

    for ax, (values, label, color) in zip(
        axes[:2],
        channels,
    ):

        ax.plot(
            time,
            values,
            color=color,
            linewidth=0.8,
        )

        for start, end in missing_signal_runs(
            values
        ):

            ax.axvspan(
                start / (sample_rate * 60),
                end / (sample_rate * 60),
                color="gray",
                alpha=0.16,
                linewidth=0,
            )

        if np.isnan(values).all():

            ax.text(
                0.5,
                0.5,
                "No valid samples",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )

        ax.set_ylabel(label)
        ax.grid(alpha=0.18)

    axes[2].step(
        time,
        afm,
        where="post",
        color="#278B69",
        linewidth=0.9,
    )

    axes[2].set_ylabel("AFM availability")

    axes[2].set_yticks([0, 1])
    axes[2].set_ylim(-0.15, 1.15)

    axes[2].set_xlabel("Time (minutes)")
    axes[2].grid(alpha=0.18)

    for ax in axes:

        ax.set_xlim(
            0,
            1024 / (sample_rate * 60),
        )


def plot_error_example(
    example,
    details,
    signal,
    output_path,
    sample_rate=1.0,
):
    """Save a single review-selection error figure."""

    from pathlib import Path

    import matplotlib.pyplot as plt

    output_path = Path(output_path)

    require(
        output_path.suffix.lower()
        in (".png", ".pdf"),
        "Unsupported figure format",
    )

    require(
        not output_path.exists(),
        "Figure already exists",
    )

    require(
        len(details) == 3
        and set(details.repeat) == {1, 2, 3},
        "Expected three repeat details",
    )

    for key in SEGMENT_KEYS + ["example_type"]:

        require(
            details[key].eq(example[key]).all(),
            "Example detail identity mismatch",
        )

    error_type = example["example_type"]

    require(
        error_type in (
            "missed_high",
            "false_alarm",
        ),
        "Invalid example type",
    )

    count = int(
        example[f"{error_type}_count"]
    )

    require(
        count > 0
        and details.error_type.eq(
            error_type
        ).sum() == count,
        "Example error count mismatch",
    )

    validate_plot_signal(signal)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 8),
        sharex=True,
        gridspec_kw={
            "height_ratios": [2, 2, 1],
        },
    )

    try:

        draw_example_signal_axes(
            axes,
            signal,
            sample_rate=sample_rate,
        )

        label = error_type.replace(
            "_", " "
        ).title()

        reader = example["reader"] or "none"

        fig.suptitle(
            f"{label} | Segment "
            f"{example['sequence_id']} | "
            f"Group {example['source_record_group']}",
            fontsize=14,
            fontweight="bold",
        )

        metadata = (
            f"Scenario {example['scenario']} | "
            f"{example['model']} | "
            f"Reader: {reader} | "
            f"Budget: {example['budget_pct']}% | "
            f"Error repeats: {count}/3\n"
            f"True disagreement: "
            f"{example['y_true']:.3f} | "
            f"Mean prediction: "
            f"{example['mean_prediction']:.3f} | "
            f"Segment MAE: "
            f"{example['segment_mae']:.3f}"
        )

        fig.text(
            0.5,
            0.91,
            metadata,
            ha="center",
            fontsize=10,
        )

        repeat_lines = []

        for row in details.sort_values(
            "repeat"
        ).itertuples():

            repeat_lines.append(
                f"R{row.repeat}/F{row.outer_fold}: "
                f"true={row.y_true:.3f}, "
                f"pred={row.y_pred:.3f}, "
                f"rank={row.score_rank}/{row.fold_size}, "
                f"high={int(row.D_high)}, "
                f"selected={int(row.selected)}, "
                f"{row.error_type}"
            )

        missing = signal["missing_ratios"]

        footer = (
            "\n".join(repeat_lines)
            + "\n"
            + f"Missingness: FHR {missing[0]:.1%} | "
            + f"UA {missing[1]:.1%} | "
            + f"AFM {missing[2]:.1%}\n"
            + "Gray regions: missing samples. "
            + "AFM: availability, not movement amplitude.\n"
            + "Review-selection error, "
            + "not clinical diagnosis."
        )

        fig.text(
            0.07,
            0.025,
            footer,
            ha="left",
            va="bottom",
            fontsize=8,
        )

        fig.tight_layout(
            rect=(0.02, 0.20, 0.98, 0.85)
        )

        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )

    finally:

        plt.close(fig)

    require(
        output_path.is_file()
        and output_path.stat().st_size > 0,
        "Figure creation failed",
    )

    return output_path


def plot_error_overview(
    examples,
    output_path,
):
    """Create a descriptive Figure 5 summary of selected cases."""

    from pathlib import Path

    import matplotlib.pyplot as plt

    output_path = Path(output_path)

    require(
        output_path.suffix.lower()
        in (".png", ".pdf"),
        "Unsupported figure format",
    )

    require(
        not output_path.exists(),
        "Figure already exists",
    )

    require(
        not examples.empty,
        "No selected examples",
    )

    require(
        all(
            examples[c].nunique(dropna=False) == 1
            for c in IDENTITY_KEYS + ["budget_pct"]
        ),
        "Expected one experiment and budget",
    )

    require(
        not examples.duplicated([
            "example_type",
            "sequence_id",
        ]).any(),
        "Duplicate overview example",
    )

    require(
        examples.example_type.isin([
            "missed_high",
            "false_alarm",
        ]).all(),
        "Invalid example type",
    )

    require(
        np.isfinite(
            examples[[
                "y_true",
                "mean_prediction",
                *QUALITY_COLUMNS,
            ]]
        ).all().all(),
        "Nonfinite overview values",
    )

    for column in QUALITY_COLUMNS:

        require(
            examples[column].between(0, 1).all(),
            "Invalid overview missingness",
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
    )

    types = (
        "missed_high",
        "false_alarm",
    )

    colors = (
        "#B84B4B",
        "#D28E35",
    )

    labels = (
        "Missed high",
        "False alarm",
    )

    try:

        for error_type, color, label in zip(
            types,
            colors,
            labels,
        ):

            part = examples[
                examples.example_type.eq(
                    error_type
                )
            ]

            axes[0, 0].scatter(
                part.y_true,
                part.mean_prediction,
                color=color,
                label=f"{label} (n={len(part)})",
                alpha=0.8,
            )

        limit = max(
            1.0,
            float(examples.y_true.max()),
            float(examples.mean_prediction.max()),
        )

        lower = min(
            0.0,
            float(examples.mean_prediction.min()),
        )

        axes[0, 0].plot(
            [lower, limit],
            [lower, limit],
            linestyle="--",
            color="gray",
            linewidth=1,
        )

        axes[0, 0].set_xlabel(
            "True disagreement"
        )

        axes[0, 0].set_ylabel(
            "Mean predicted disagreement"
        )

        axes[0, 0].set_title(
            "A. Selected error examples"
        )

        axes[0, 0].legend(fontsize=8)

        for ax, column, title in zip(
            [
                axes[0, 1],
                axes[1, 0],
                axes[1, 1],
            ],
            QUALITY_COLUMNS,
            [
                "B. FHR missingness",
                "C. UA missingness",
                "D. AFM missingness",
            ],
        ):

            for position, error_type, color in zip(
                [1, 2],
                types,
                colors,
            ):

                part = examples[
                    examples.example_type.eq(
                        error_type
                    )
                ]

                values = part[column].to_numpy()

                if len(values):

                    ax.boxplot(
                        values,
                        positions=[position],
                        widths=0.35,
                        showfliers=False,
                        patch_artist=True,
                        boxprops={
                            "facecolor": color,
                            "alpha": 0.25,
                        },
                    )

                    offsets = np.linspace(
                        -0.12,
                        0.12,
                        len(values),
                    )

                    ax.scatter(
                        position + offsets,
                        values,
                        color=color,
                        s=15,
                        alpha=0.7,
                    )

                else:

                    ax.text(
                        position,
                        0.5,
                        "No examples",
                        ha="center",
                        fontsize=9,
                    )

            ax.set_xticks(
                [1, 2],
                labels,
            )

            ax.set_xlim(0.5, 2.5)
            ax.set_ylim(-0.05, 1.05)
            ax.set_ylabel("Missing fraction")
            ax.set_title(title)

        for ax in axes.flat:

            ax.grid(alpha=0.15)

        first = examples.iloc[0]

        fig.suptitle(
            "Figure 5 — Review-selection error analysis\n"
            f"Scenario {first.scenario} | "
            f"{first.model} | "
            f"Reader: {first.reader or 'none'} | "
            f"Budget: {first.budget_pct}%",
            fontsize=14,
        )

        fig.text(
            0.5,
            0.025,
            "Selected cases only; not population estimates. "
            "Repeated predictions are aggregated by segment. "
            "Categories may overlap.",
            ha="center",
            fontsize=8,
        )

        fig.tight_layout(
            rect=(0.02, 0.06, 0.98, 0.91)
        )

        fig.savefig(
            output_path,
            dpi=180,
            bbox_inches="tight",
            facecolor="white",
        )

    finally:

        plt.close(fig)

    require(
        output_path.is_file()
        and output_path.stat().st_size > 0,
        "Overview creation failed",
    )

    return output_path


def error_experiment_id(
    model,
    scenario,
    reader,
    budget_pct,
):
    """Return a filesystem-safe analysis identity."""

    require(
        model in (
            "RF",
            "CNN",
            "XGBoost",
            "Ridge",
            "Ridge_Raters",
        ),
        "Unsupported regression model",
    )

    require(
        scenario in ("A", "B"),
        "Invalid scenario",
    )

    require(
        (
            scenario == "A"
            and reader == ""
        )
        or (
            scenario == "B"
            and reader in (
                "doctor1",
                "doctor2",
                "doctor3",
            )
        ),
        "Invalid scenario-reader combination",
    )

    require(
        budget_pct in BUDGETS,
        "Unsupported review budget",
    )

    rotation = (
        f"-{reader}" if reader else ""
    )

    return (
        f"{model.lower()}-scenario-"
        f"{scenario.lower()}{rotation}"
        f"-budget-{budget_pct}"
    )


def load_error_inputs(
    prediction_path,
    model,
    scenario,
    reader,
    budget_pct,
):
    """Load and validate official held-out analysis inputs."""

    from pathlib import Path

    from .h3_analysis import (
        load_h3_inputs,
        FEATURES_PATH,
    )

    error_experiment_id(
        model,
        scenario,
        reader,
        budget_pct,
    )

    prediction_path = Path(
        prediction_path
    ).resolve()

    require(
        prediction_path.is_file(),
        "Prediction file not found",
    )

    predictions = pd.read_csv(
        prediction_path
    )

    predictions["reader"] = (
        predictions.reader.fillna("")
    )

    predictions = predictions.loc[
        predictions.model.eq(model)
        & predictions.scenario.eq(scenario)
        & predictions.reader.eq(reader)
    ].copy()

    segment, folds = load_h3_inputs()

    checked = validate_h3_predictions(
        predictions,
        segment,
        folds,
        reader=reader,
    )

    checked["reader"] = (
        checked.reader.fillna("")
    )

    features = pd.read_csv(
        FEATURES_PATH
    )

    return checked, segment, folds, features


def build_selection_summary(examples):
    """Report requested and achieved example counts."""

    rows = []

    for error_type in (
        "missed_high",
        "false_alarm",
    ):

        part = examples[
            examples.example_type.eq(
                error_type
            )
        ]

        rows.append({
            "example_type": error_type,
            "selected_count": len(part),
            "unique_segments": int(
                part.sequence_id.nunique()
            ),
            "unique_source_groups": int(
                part.source_record_group.nunique()
            ),
        })

    return pd.DataFrame(rows)


def write_error_outputs(
    output_path,
    records,
    examples,
    details,
    signals,
    metadata,
):
    """Write analysis outputs without overwriting prior runs."""

    import os
    import tempfile

    from pathlib import Path

    from .experiment_utils import (
        atomic_write_csv,
        atomic_write_json,
        sha256_file,
    )

    output_path = Path(
        output_path
    ).resolve()

    require(
        not output_path.exists(),
        "Output directory already exists",
    )

    require(
        not records.empty,
        "Empty error records",
    )

    require(
        len(details) == 3 * len(examples),
        "Incomplete example details",
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix=".error_analysis_",
        dir=output_path.parent,
    ) as temporary:

        root = Path(temporary) / "output"

        root.mkdir()

        tables = {
            "error_records.csv": records,
            "fold_error_summary.csv":
                summarize_fold_errors(records),
            "segment_error_summary.csv":
                aggregate_selection_errors(records),
            "selected_examples.csv": examples,
            "example_repeat_details.csv": details,
            "selection_summary.csv":
                build_selection_summary(examples),
        }

        for filename, table in tables.items():

            atomic_write_csv(
                root / filename,
                table,
            )

        for _, example in examples.iterrows():

            part = details.loc[
                details.example_type.eq(
                    example.example_type
                )
                & details.sequence_id.eq(
                    example.sequence_id
                )
            ]

            name = (
                f"{int(example.example_rank):02d}"
                f"_segment_"
                f"{int(example.sequence_id)}"
            )

            for suffix in ("png", "pdf"):

                plot_error_example(
                    example,
                    part,
                    signals[example.sequence_id],
                    root / "figures"
                    / example.example_type
                    / f"{name}.{suffix}",
                )

        if not examples.empty:

            for suffix in ("png", "pdf"):

                plot_error_overview(
                    examples,
                    root / "figures"
                    / f"figure5.{suffix}",
                )

        artifacts = []

        for path in sorted(root.rglob("*")):

            if path.is_file():

                artifacts.append({
                    "path": str(
                        path.relative_to(root)
                    ),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                })

        checksums = pd.DataFrame(artifacts)

        atomic_write_csv(
            root / "artifact_checksums.csv",
            checksums,
        )

        manifest = {
            **metadata,
            "schema_version": 1,
            "analysis": "review_selection_errors",
            "status": "completed",
            "prediction_count": len(records),
            "unique_segments": int(
                records.sequence_id.nunique()
            ),
            "selected_examples": len(examples),
            "repeat_detail_count": len(details),
            "artifact_count": len(artifacts),
            "figure5_created": not examples.empty,
            "model_retraining": False,
            "artifact_checksums_sha256":
                sha256_file(
                    root / "artifact_checksums.csv"
                ),
        }

        atomic_write_json(
            root / "manifest.json",
            manifest,
        )

        for item in artifacts:

            path = root / item["path"]

            require(
                sha256_file(path)
                == item["sha256"],
                "Output checksum mismatch",
            )

        require(
            not output_path.exists(),
            "Output directory already exists",
        )

        os.rename(root, output_path)

    return output_path


def main(argv=None):
    """Command-line interface for error analysis."""

    import argparse
    import platform
    import subprocess

    from pathlib import Path
    from datetime import datetime, timezone

    from .experiment_utils import sha256_file

    parser = argparse.ArgumentParser(
        description=(
            "Held-out review-selection error analysis"
        )
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model",
        choices=[
            "RF",
            "CNN",
            "XGBoost",
            "Ridge",
            "Ridge_Raters",
        ],
        required=True,
    )

    parser.add_argument(
        "--scenario",
        choices=["A", "B"],
        required=True,
    )

    parser.add_argument(
        "--reader",
        choices=[
            "doctor1",
            "doctor2",
            "doctor3",
        ],
        default="",
    )

    parser.add_argument(
        "--budget",
        type=int,
        choices=BUDGETS,
        required=True,
    )

    parser.add_argument(
        "--n-per-type",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--output",
        type=Path,
    )

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    modes.add_argument(
        "--check-only",
        action="store_true",
    )

    modes.add_argument(
        "--run",
        action="store_true",
    )

    args = parser.parse_args(argv)

    try:

        identity = error_experiment_id(
            args.model,
            args.scenario,
            args.reader,
            args.budget,
        )

        require(
            args.n_per_type > 0,
            "Invalid example count",
        )

        require(
            not (
                args.check_only
                and args.output is not None
            ),
            "--output requires --run",
        )

        output = args.output

        if output is None:

            output = (
                Path(__file__).resolve().parent.parent
                / "reports"
                / "error_analysis"
                / identity
            )

        if args.run:

            require(
                not output.exists(),
                "Output directory already exists",
            )

    except ValueError as exc:

        parser.error(str(exc))

    from . import h3_analysis
    from . import cnn_data

    input_paths = {
        "predictions": args.predictions,
        "features": h3_analysis.FEATURES_PATH,
        "targets": h3_analysis.TARGETS_PATH,
        "folds": h3_analysis.FOLDS_PATH,
    }

    if args.run:

        input_paths["raw_signals"] = (
            cnn_data.RAW_PATH
        )

    source_paths = {
        "error_analysis": Path(__file__),
        "h3_analysis": Path(
            h3_analysis.__file__
        ),
        "cnn_data": Path(
            cnn_data.__file__
        ),
    }

    source_root = Path(__file__).resolve().parent

    for name in (
        "budget_metrics",
        "stage7_table",
        "experiment_utils",
    ):

        source_paths[name] = (
            source_root / f"{name}.py"
        )

    def snapshot(paths):

        return {
            name: {
                "path": str(
                    Path(path).resolve()
                ),
                "sha256": sha256_file(path),
            }
            for name, path in paths.items()
        }

    inputs_before = snapshot(input_paths)
    sources_before = snapshot(source_paths)

    predictions, segment, folds, features = (
        load_error_inputs(
            args.predictions,
            args.model,
            args.scenario,
            args.reader,
            args.budget,
        )
    )

    print("Experiment:", identity)
    print("Validated predictions:", len(predictions))

    if args.check_only:

        require(
            snapshot(input_paths)
            == inputs_before,
            "Input files changed",
        )

        require(
            snapshot(source_paths)
            == sources_before,
            "Source files changed",
        )

        print("Real error selection: NO")
        print("Output creation: NO")
        print("ERROR ANALYSIS CHECK-ONLY: PASS")

        return 0

    records = build_error_records(
        predictions,
        segment,
        folds,
        args.budget,
        reader=args.reader,
    )

    aggregated = aggregate_selection_errors(
        records
    )

    examples = select_error_examples(
        aggregated,
        n_per_type=args.n_per_type,
    )

    examples = attach_signal_quality(
        examples,
        features,
    )

    details = build_example_details(
        examples,
        records,
    )

    signals = (
        load_example_signals(examples)
        if not examples.empty
        else {}
    )

    for row in examples.itertuples():

        np.testing.assert_allclose(
            signals[row.sequence_id][
                "missing_ratios"
            ],
            [
                row.fhr_missing_ratio,
                row.ua_missing_ratio,
                row.afm_missing_ratio,
            ],
            atol=1e-10,
            rtol=0,
        )

    require(
        snapshot(input_paths) == inputs_before,
        "Input files changed",
    )

    require(
        snapshot(source_paths) == sources_before,
        "Source files changed",
    )

    root = source_root.parent

    def git(*arguments):

        return subprocess.check_output(
            ["git", *arguments],
            cwd=root,
            text=True,
        ).strip()

    metadata = {
        "experiment_id": identity,
        "scenario": args.scenario,
        "reader": args.reader,
        "model": args.model,
        "target": (
            f"D_B_{args.reader}"
            if args.reader else "D_SD"
        ),
        "budget_pct": args.budget,
        "requested_per_type": args.n_per_type,
        "unique_groups_per_type": True,
        "sample_rate_assumed_hz": 1.0,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git(
            "branch", "--show-current"
        ),
        "git_working_tree": git(
            "status", "--short"
        ),
        "inputs": inputs_before,
        "sources": sources_before,
        "clinical_diagnosis": False,
    }

    result = write_error_outputs(
        output,
        records,
        examples,
        details,
        signals,
        metadata,
    )

    print("Output:", result)
    print("ERROR ANALYSIS RUN: PASS")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())
