"""Shared CTG event candidate detection functions."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter

def calculate_fhr_event_features(
    signal,
    outlier_mask,
    return_events=False
):

    clean_signal = signal.astype(float).copy()
    clean_signal[outlier_mask] = np.nan

    result = {}

    events = {
        "baseline": np.nan,
        "fhr_acc": [],
        "fhr_dec": []
    }

    for prefix in ["fhr_acc", "fhr_dec"]:

        result.update({
            f"{prefix}_candidate_count": np.nan,
            f"{prefix}_mean_duration_s": np.nan,
            f"{prefix}_max_duration_s": np.nan,
            f"{prefix}_mean_amplitude": np.nan,
            f"{prefix}_max_amplitude": np.nan,
            f"{prefix}_total_area": np.nan
        })

    valid_values = clean_signal[
        np.isfinite(clean_signal)
    ]

    if len(valid_values) < 120:
        return (result, events) if return_events else result

    baseline = np.median(valid_values)

    events["baseline"] = float(baseline)

    residual = clean_signal - baseline

    for prefix, deviation in [
        ("fhr_acc", residual),
        ("fhr_dec", -residual)
    ]:

        event_mask = (
            np.isfinite(deviation)
            & (deviation >= 15)
        )

        changes = np.diff(
            np.r_[False, event_mask, False].astype(int)
        )

        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        durations = []
        amplitudes = []
        areas = []

        for start, end in zip(starts, ends):

            duration = end - start

            if duration < 15 or duration >= 600:
                continue

            # Sınırda kesilmiş olayları dışarıda bırak
            if start == 0 or end == len(deviation):
                continue

            # Eksik veriyle kesilen olayları dışarıda bırak
            if not (
                np.isfinite(deviation[start - 1])
                and np.isfinite(deviation[end])
            ):
                continue

            event = deviation[start:end]

            durations.append(duration)
            amplitudes.append(np.max(event))
            areas.append(np.sum(event))

            # Görsel inceleme için olay bilgilerini sakla
            events[prefix].append({
                "start": int(start),
                "end": int(end),
                "duration_s": int(duration),
                "amplitude": float(np.max(event)),
                "area": float(np.sum(event))
            })

        result.update({

            f"{prefix}_candidate_count": len(durations),

            f"{prefix}_mean_duration_s": (
                np.mean(durations)
                if durations else np.nan
            ),

            f"{prefix}_max_duration_s": (
                np.max(durations)
                if durations else np.nan
            ),

            f"{prefix}_mean_amplitude": (
                np.mean(amplitudes)
                if amplitudes else np.nan
            ),

            f"{prefix}_max_amplitude": (
                np.max(amplitudes)
                if amplitudes else np.nan
            ),

            f"{prefix}_total_area": (
                np.sum(areas)
                if areas else 0.0
            )
        })

    if return_events:
        return result, events

    return result



def calculate_fhr_rate_features(signal, outlier_mask):

    clean_signal = signal.astype(float).copy()
    clean_signal[outlier_mask] = np.nan

    valid_mask = np.isfinite(clean_signal)

    result = {}

    for prefix, condition in [
        ("fhr_tachy", clean_signal > 160),
        ("fhr_brady", clean_signal < 110)
    ]:

        result.update({
            f"{prefix}_total_duration_s": np.nan,
            f"{prefix}_longest_duration_s": np.nan,
            f"{prefix}_runs_ge60s": np.nan,
            f"{prefix}_runs_ge600s": np.nan
        })

        if np.sum(valid_mask) < 120:
            continue

        event_mask = valid_mask & condition

        changes = np.diff(
            np.r_[False, event_mask, False].astype(int)
        )

        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0]

        durations = ends - starts

        result.update({

            f"{prefix}_total_duration_s": int(
                np.sum(event_mask)
            ),

            f"{prefix}_longest_duration_s": (
                int(np.max(durations))
                if len(durations) > 0 else 0
            ),

            f"{prefix}_runs_ge60s": int(
                np.sum(durations >= 60)
            ),

            f"{prefix}_runs_ge600s": int(
                np.sum(durations >= 600)
            )
        })

    return result



def get_valid_runs(signal):
    """
    Eksik değerlerin arasından geçmeden,
    kesintisiz geçerli sinyal parçalarını bulur.
    """

    valid = np.isfinite(signal)

    changes = np.diff(
        np.r_[False, valid, False].astype(int)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    return list(zip(starts, ends))



def detect_ua_candidates(signal):

    smoothed = np.full(len(signal), np.nan)
    baseline = np.full(len(signal), np.nan)

    candidate_indices = []
    candidate_prominences = []
    candidate_widths = []

    runs = get_valid_runs(signal)

    for start, end in runs:

        segment = signal[start:end]
        length = len(segment)

        if length < 15:
            continue

        # Sinyali yumuşat
        window = min(
            11,
            length if length % 2 == 1 else length - 1
        )

        if window < 5:
            continue

        smooth_segment = savgol_filter(
            segment,
            window_length=window,
            polyorder=2
        )

        smoothed[start:end] = smooth_segment

        # Yerel başlangıç seviyesini tahmin et
        baseline_segment = (
            pd.Series(smooth_segment)
            .rolling(
                window=181,
                center=True,
                min_periods=1
            )
            .quantile(0.20)
            .to_numpy()
        )

        baseline[start:end] = baseline_segment

        residual = smooth_segment - baseline_segment

        # Daha belirgin ve geniş tepeleri seç
        peaks, properties = find_peaks(
            residual,
            prominence=8,
            distance=30,
            width=10
        )

        # Uzun süre 100 seviyesinde sabit kalan
        # bölgeleri doygunluk/ölçüm sınırı adayı say
        saturation_mask = segment >= 99.5

        saturation_runs = get_valid_runs(
            np.where(
                saturation_mask,
                segment,
                np.nan
            )
        )

        saturated_intervals = []

        for sat_start, sat_end in saturation_runs:

            if sat_end - sat_start >= 5:
                saturated_intervals.append(
                    (sat_start, sat_end)
                )

        for j, peak in enumerate(peaks):

            # Tepe çevresinde doygun bölge var mı?
            near_saturation = any(
                sat_start - 20 <= peak < sat_end + 20
                for sat_start, sat_end in saturated_intervals
            )

            if near_saturation:
                continue

            candidate_indices.append(start + peak)

            candidate_prominences.append(
                float(properties["prominences"][j])
            )

            candidate_widths.append(
                float(properties["widths"][j])
            )

    return {
        "smoothed": smoothed,
        "baseline": baseline,
        "candidate_indices": np.asarray(
            candidate_indices,
            dtype=int
        ),
        "candidate_prominences": np.asarray(
            candidate_prominences,
            dtype=float
        ),
        "candidate_widths": np.asarray(
            candidate_widths,
            dtype=float
        )
    }



def calculate_ua_candidate_features(signal):

    result = {
        "ua_candidate_count": np.nan,
        "ua_candidate_prominence_mean": np.nan,
        "ua_candidate_prominence_max": np.nan,
        "ua_candidate_prominence_std": np.nan,
        "ua_candidate_width_mean_s": np.nan,
        "ua_candidate_width_max_s": np.nan,
        "ua_candidate_width_std_s": np.nan,
        "ua_candidate_interval_mean_s": np.nan,
        "ua_candidate_interval_std_s": np.nan
    }

    valid_runs = [
        (start, end)
        for start, end in get_valid_runs(signal)
        if end - start >= 15
    ]

    if not valid_runs:
        return result

    detection = detect_ua_candidates(signal)

    peaks = detection["candidate_indices"]
    prominences = detection["candidate_prominences"]
    widths = detection["candidate_widths"]

    result["ua_candidate_count"] = len(peaks)

    if len(peaks) == 0:
        return result

    # Tepe belirginliği
    result.update({
        "ua_candidate_prominence_mean": float(
            np.mean(prominences)
        ),
        "ua_candidate_prominence_max": float(
            np.max(prominences)
        ),
        "ua_candidate_prominence_std": float(
            np.std(prominences)
        )
    })

    # Tepe genişliği
    result.update({
        "ua_candidate_width_mean_s": float(
            np.mean(widths)
        ),
        "ua_candidate_width_max_s": float(
            np.max(widths)
        ),
        "ua_candidate_width_std_s": float(
            np.std(widths)
        )
    })

    # Eksik veri boşluklarını aşmadan
    # tepeler arasındaki süreleri hesapla
    intervals = []

    for start, end in valid_runs:

        run_peaks = peaks[
            (peaks >= start) & (peaks < end)
        ]

        if len(run_peaks) >= 2:
            intervals.extend(
                np.diff(run_peaks)
            )

    if len(intervals) > 0:

        result.update({
            "ua_candidate_interval_mean_s": float(
                np.mean(intervals)
            ),
            "ua_candidate_interval_std_s": float(
                np.std(intervals)
            )
        })

    return result
