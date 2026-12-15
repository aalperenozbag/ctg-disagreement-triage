
import numpy as np

from event_detection import (
    get_valid_runs,
    calculate_fhr_event_features,
    detect_ua_candidates
)


def longest_missing(signal):

    missing = np.isnan(signal)

    padded = np.r_[False, missing, False]
    changes = np.diff(padded.astype(int))

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    return int(max(ends - starts, default=0))


def calculate_additional_features(
    raw_fhr,
    raw_ua,
    raw_afm,
    processed_fhr,
    outlier_mask
):

    invalid = (
        np.isfinite(raw_fhr)
        & ((raw_fhr < 50) | (raw_fhr > 210))
    )

    jumps = np.zeros(len(raw_fhr), dtype=bool)

    jumps[1:] = (
        np.isfinite(raw_fhr[:-1])
        & np.isfinite(raw_fhr[1:])
        & (np.abs(np.diff(raw_fhr)) > 25)
    )

    result = {
        "fhr_longest_missing_s": longest_missing(raw_fhr),
        "ua_longest_missing_s": longest_missing(raw_ua),
        "afm_longest_missing_s": longest_missing(raw_afm),
        "fhr_raw_invalid_count": int(invalid.sum()),
        "fhr_raw_jump_count": int(jumps.sum()),
        "fhr_raw_artifact_count": int((invalid | jumps).sum()),
        "fhr_event_excluded_baseline": np.nan,
        "fhr_ua_coincident_dec_count": np.nan,
        "fhr_ua_coincident_dec_ratio": np.nan
    }

    clean = processed_fhr.astype(float).copy()
    clean[outlier_mask] = np.nan

    if np.isfinite(clean).sum() < 120:
        return result

    _, events = calculate_fhr_event_features(
        processed_fhr,
        outlier_mask,
        return_events=True
    )

    for event_type in ["fhr_acc", "fhr_dec"]:
        for event in events[event_type]:
            clean[event["start"]:event["end"]] = np.nan

    if np.isfinite(clean).sum() >= 120:
        result["fhr_event_excluded_baseline"] = float(
            np.nanmedian(clean)
        )

    ua_runs = get_valid_runs(raw_ua)

    if not any(
        end - start >= 15
        for start, end in ua_runs
    ):
        return result

    ua_events = detect_ua_candidates(raw_ua)

    peaks = ua_events["candidate_indices"]

    decelerations = events["fhr_dec"]

    # Evaluate only decelerations with sufficient
    # observed UA coverage during the event.

    evaluable = []

    for event in decelerations:

        start = event["start"]
        end = event["end"]

        coverage = np.isfinite(
            raw_ua[start:end]
        ).mean()

        if coverage >= 0.8:
            evaluable.append(event)

    if not decelerations:
        result["fhr_ua_coincident_dec_count"] = 0
        return result

    if not evaluable:
        return result

    count = sum(
        np.any(
            (peaks >= event["start"])
            & (peaks < event["end"])
        )
        for event in evaluable
    )

    result["fhr_ua_coincident_dec_count"] = int(count)

    result["fhr_ua_coincident_dec_ratio"] = (
        count / len(evaluable)
    )

    return result
