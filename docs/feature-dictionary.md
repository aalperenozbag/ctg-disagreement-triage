# CTG Feature Dictionary

## Overview

This document describes the 52 extracted features and the segment identifier used across the feature datasets.

The dataset contains 3,701 CTG segments, each containing 1,024 samples.

The signal feature dataset (`features.csv`) contains 47 signal-derived features:

| Feature group | Number of features |
|---|---:|
| FHR features | 24 |
| UA features | 16 |
| AFM features | 5 |
| FHR-UA relationship features | 2 |
| **Total signal features** | **47** |

The segment identifier (`sequence_id`) is included in both feature datasets for record matching and traceability.

Doctor disagreement features are stored separately in `doctor_disagreement_features.csv`, which contains five doctor-derived features and the segment identifier.

Doctor-derived features describe differences between expert ratings and must not be used as predictor inputs when predicting doctor disagreement.
## 1. Segment Identifier

| Column | Description |
|---|---|
| `sequence_id` | Unique identifier associated with each CTG segment. Used for record matching and traceability. |

`sequence_id` is an identifier, not a predictive feature. It must be excluded from model input matrices.

## 2. FHR Features

FHR represents the fetal heart rate signal.

| Feature | Description | Unit |
|---|---|---|
| `fhr_mean` | Mean fetal heart rate | bpm |
| `fhr_median` | Median fetal heart rate | bpm |
| `fhr_std` | Standard deviation of FHR | bpm |
| `fhr_min` | Minimum FHR value | bpm |
| `fhr_max` | Maximum FHR value | bpm |
| `fhr_range` | Difference between maximum and minimum FHR | bpm |
| `fhr_q05` | 5th percentile of FHR | bpm |
| `fhr_q25` | 25th percentile of FHR | bpm |
| `fhr_q75` | 75th percentile of FHR | bpm |
| `fhr_q95` | 95th percentile of FHR | bpm |
| `fhr_iqr` | Interquartile range (Q75 - Q25) | bpm |
| `fhr_mad` | Median absolute deviation | bpm |
| `fhr_cv` | Coefficient of variation (standard deviation / absolute mean) | Ratio |
| `fhr_mean_abs_diff` | Mean absolute difference between consecutive valid samples | bpm/sample |
| `fhr_max_abs_diff` | Maximum absolute difference between consecutive valid samples | bpm/sample |
| `fhr_std_diff` | Standard deviation of absolute consecutive-sample differences | bpm/sample |
| `fhr_pct_diff_gt25` | Percentage of valid consecutive pairs with an absolute difference greater than 25 | % |
| `fhr_pct_below110` | Percentage of valid FHR samples below 110 | % |
| `fhr_pct_110_160` | Percentage of valid FHR samples between 110 and 160, inclusive | % |
| `fhr_pct_above160` | Percentage of valid FHR samples above 160 | % |
| `fhr_missing_ratio` | Proportion of originally missing FHR samples | Ratio |
| `fhr_interpolated_ratio` | Proportion of samples filled by interpolation | Ratio |
| `fhr_raw_outlier_ratio` | Proportion of samples flagged by the raw FHR outlier mask | Ratio |
| `fhr_processed_outlier_ratio` | Proportion of samples flagged by the processed FHR outlier mask | Ratio |

## 3. UA Features

UA represents the uterine activity signal.

| Feature | Description | Unit |
|---|---|---|
| `ua_mean` | Mean UA value | Dataset units |
| `ua_median` | Median UA value | Dataset units |
| `ua_std` | Standard deviation of UA | Dataset units |
| `ua_min` | Minimum UA value | Dataset units |
| `ua_max` | Maximum UA value | Dataset units |
| `ua_range` | Difference between maximum and minimum UA | Dataset units |
| `ua_q05` | 5th percentile of UA | Dataset units |
| `ua_q95` | 95th percentile of UA | Dataset units |
| `ua_mean_abs_diff` | Mean absolute difference between consecutive valid samples | Dataset units/sample |
| `ua_max_abs_diff` | Maximum absolute difference between consecutive valid samples | Dataset units/sample |
| `ua_constant_runs_ge10s` | Number of constant regions lasting at least 10 seconds | Count |
| `ua_constant_runs_ge30s` | Number of constant regions lasting at least 30 seconds | Count |
| `ua_constant_runs_ge60s` | Number of constant regions lasting at least 60 seconds | Count |
| `ua_max_constant_run_s` | Maximum duration of a constant UA region | Seconds |
| `ua_missing_ratio` | Proportion of originally missing UA samples | Ratio |
| `ua_interpolated_ratio` | Proportion of originally missing UA samples filled during preprocessing | Ratio |

UA constant-region features describe flat or unchanging signal sections. They should not be interpreted as confirmed uterine contractions.

## 4. AFM Features

AFM represents the fetal movement signal.

| Feature | Description | Unit |
|---|---|---|
| `afm_missing_ratio` | Proportion of missing AFM samples | Ratio |
| `afm_valid_count` | Number of non-missing AFM samples | Count |
| `afm_std` | Standard deviation of valid AFM values | Dataset units |
| `afm_unique_count` | Number of unique valid AFM values | Count |
| `afm_is_constant` | Indicates whether all valid AFM values are identical (1 = constant, 0 = variable) | Binary |

If a segment contains no valid AFM samples, `afm_missing_ratio` is 1, `afm_valid_count` and `afm_unique_count` are 0, while `afm_std` and `afm_is_constant` are NaN.

AFM features are retained to document signal availability and variability. However, the dataset has substantial AFM missingness, and observed AFM values are almost entirely constant. Therefore, these features have limited variability and should be interpreted cautiously.

## 5. FHR-UA Relationship Features

These features describe the relationship between fetal heart rate and uterine activity.

| Feature | Description | Unit |
|---|---|---|
| `fhr_ua_valid_pair_count` | Number of time points where both FHR and UA have valid observations | Count |
| `fhr_ua_correlation` | Pearson correlation between FHR and UA at paired valid time points | Correlation coefficient |

The correlation is calculated using corresponding valid observations from both channels. It describes a statistical association and does not establish a causal relationship.

The correlation may be undefined when there are insufficient valid pairs or when one of the signals has no variability.

## 6. Doctor Disagreement Features

These features are derived from the three doctor ratings in the dataset.

| Feature | Description | Unit |
|---|---|---|
| `doctor_score_range` | Difference between the maximum and minimum doctor ratings | Rating scale |
| `doctor_score_std` | Standard deviation of the three doctor ratings | Rating scale |
| `doctor1_doctor2_diff` | Difference between doctor 1 and doctor 2 ratings | Rating scale |
| `doctor1_doctor3_diff` | Difference between doctor 1 and doctor 3 ratings | Rating scale |
| `doctor2_doctor3_diff` | Difference between doctor 2 and doctor 3 ratings | Rating scale |

These features summarize disagreement among the three doctors. Pairwise differences preserve the direction of the rating difference according to the subtraction order implemented in the feature extraction code.

**Important: Target leakage prevention**

Doctor-derived features must not be used as input predictors when the modeling objective is to predict doctor disagreement or a target derived from doctor ratings. They directly encode information about the expert ratings and can cause target leakage.

They may be retained for disagreement analysis, descriptive statistics, and target construction where appropriate.

## 7. Calculation Notes

- Each segment contains 1,024 samples.
- The sampling frequency is 1 Hz.
- Consecutive-sample differences are calculated only when both adjacent samples are valid.
- Missing values are excluded from signal statistical calculations.
- FHR interpolation is limited to short internal gaps.
- UA constant regions are identified from the original signal. Missing values separate constant regions.
- Missingness and interpolation ratios range from 0 to 1.
- Percentage-based features range from 0 to 100.
- UA and AFM measurements are expressed in the units stored in the dataset; no physical unit is assumed here.
- `sequence_id` is retained for identification and record matching, not as a model input.

## 8. Data Quality Considerations

- The dataset contains 3,701 segments.
- One segment (index 3696) contains no valid UA samples.
- UA statistical features for that segment are therefore NaN.
- These missing values are intentionally preserved and are not replaced with zero.
- AFM has a high missing-data ratio (approximately 83.62%).
- Almost all segments with observed AFM values contain only one unique value, limiting the usefulness of AFM variability features.
- FHR threshold-based features are descriptive signal statistics and should not be interpreted as standalone clinical classifications.

## 9. Modeling Considerations

For predictive modeling:

- Exclude `sequence_id` from the predictor matrix.
- Exclude all five doctor-derived features from predictor inputs when predicting doctor disagreement.
- Use signal-derived features as candidate predictors, subject to data-quality assessment and the experiment's defined target.
- Ensure that train, validation, and test splits respect source-record grouping to reduce information leakage between related segments.
- Keep target construction separate from predictor feature selection.

## 10. Limitations

The dataset contains signals sampled at 1 Hz. Features requiring higher-frequency beat-to-beat information cannot be reliably reconstructed from this sampling resolution.

UA candidate events are exploratory signal-analysis results and are not clinically validated contraction annotations.

AFM features have limited interpretability because of extensive missingness and near-constant observed values.

The extracted features are intended for research and downstream data analysis. They do not independently establish clinical diagnoses.
