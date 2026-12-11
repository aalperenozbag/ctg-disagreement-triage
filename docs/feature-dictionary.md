
# CTG Feature Dictionary

## Overview

This document describes the 40 features extracted from the FHR and UA signals.

The feature extraction process uses 3,701 CTG segments, each containing 1,024 samples.

FHR and UA statistical features are calculated from preprocessed signals. Missingness and interpolation ratios are calculated using the original and preprocessed signals. UA constant-region features are calculated from the original UA signal.

## 1. FHR Features

FHR represents the fetal heart rate signal.

| Feature | Description | Unit |
|---|---|---|
| fhr_mean | Mean fetal heart rate | bpm |
| fhr_median | Median fetal heart rate | bpm |
| fhr_std | Standard deviation of FHR | bpm |
| fhr_min | Minimum FHR value | bpm |
| fhr_max | Maximum FHR value | bpm |
| fhr_range | Difference between maximum and minimum FHR | bpm |
| fhr_q05 | 5th percentile of FHR | bpm |
| fhr_q25 | 25th percentile of FHR | bpm |
| fhr_q75 | 75th percentile of FHR | bpm |
| fhr_q95 | 95th percentile of FHR | bpm |
| fhr_iqr | Interquartile range (Q75 - Q25) | bpm |
| fhr_mad | Median absolute deviation | bpm |
| fhr_cv | Coefficient of variation (std / absolute mean) | Ratio |
| fhr_mean_abs_diff | Mean absolute difference between consecutive valid samples | bpm/sample |
| fhr_max_abs_diff | Maximum absolute difference between consecutive valid samples | bpm/sample |
| fhr_std_diff | Standard deviation of absolute consecutive-sample differences | bpm/sample |
| fhr_pct_diff_gt25 | Percentage of valid consecutive pairs with an absolute difference greater than 25 | % |
| fhr_pct_below110 | Percentage of valid FHR samples below 110 | % |
| fhr_pct_110_160 | Percentage of valid FHR samples between 110 and 160, inclusive | % |
| fhr_pct_above160 | Percentage of valid FHR samples above 160 | % |
| fhr_missing_ratio | Proportion of originally missing FHR samples | Ratio |
| fhr_interpolated_ratio | Proportion of samples filled by interpolation | Ratio |
| fhr_raw_outlier_ratio | Proportion of samples flagged by the raw FHR outlier mask | Ratio |
| fhr_processed_outlier_ratio | Proportion of samples flagged by the processed FHR outlier mask | Ratio |

## 2. UA Features

UA represents the uterine activity signal.

| Feature | Description | Unit |
|---|---|---|
| ua_mean | Mean UA value | Dataset units |
| ua_median | Median UA value | Dataset units |
| ua_std | Standard deviation of UA | Dataset units |
| ua_min | Minimum UA value | Dataset units |
| ua_max | Maximum UA value | Dataset units |
| ua_range | Difference between maximum and minimum UA | Dataset units |
| ua_q05 | 5th percentile of UA | Dataset units |
| ua_q95 | 95th percentile of UA | Dataset units |
| ua_mean_abs_diff | Mean absolute difference between consecutive valid samples | Dataset units/sample |
| ua_max_abs_diff | Maximum absolute difference between consecutive valid samples | Dataset units/sample |
| ua_constant_runs_ge10s | Number of constant regions lasting at least 10 seconds | Count |
| ua_constant_runs_ge30s | Number of constant regions lasting at least 30 seconds | Count |
| ua_constant_runs_ge60s | Number of constant regions lasting at least 60 seconds | Count |
| ua_max_constant_run_s | Maximum duration of a constant UA region | Seconds |
| ua_missing_ratio | Proportion of originally missing UA samples | Ratio |
| ua_interpolated_ratio | Proportion of originally missing UA samples filled during preprocessing | Ratio |

## 3. Calculation Notes

- Each segment contains 1,024 samples.
- The sampling frequency is 1 Hz.
- Consecutive-sample differences are calculated only when both adjacent samples are valid.
- Missing values are excluded from statistical calculations.
- FHR interpolation is limited to short internal gaps.
- UA constant regions are identified from the original signal. Missing values separate constant regions.
- Missingness and interpolation ratios range from 0 to 1.
- Percentage-based features range from 0 to 100.
- UA measurements are expressed in the units stored in the dataset; no physical unit is assumed here.

## 4. Data Quality Considerations

- One segment (index 3696) contains no valid UA samples.
- UA statistical features for this segment are therefore NaN.
- These missing values are intentionally preserved and are not replaced with zero.
- AFM features are excluded because all non-missing AFM values in the released dataset are constant at 60.
- FHR threshold-based features are descriptive signal statistics and should not be interpreted as standalone clinical classifications.

## 5. Limitations

The dataset contains signals sampled at 1 Hz. Features requiring higher-frequency beat-to-beat information cannot be reliably reconstructed from this sampling resolution.

The extracted features are intended for research and downstream data analysis. They do not independently establish clinical diagnoses.
