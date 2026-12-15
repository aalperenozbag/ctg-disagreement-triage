# CTG Feature Dictionary

## Overview

This document describes the 95 extracted features and the segment identifier used across the CTG feature datasets.

The dataset contains 3,701 CTG segments, each containing 1,024 samples.

The signal feature dataset (`features.csv`) contains 90 signal-derived features.

| Feature group | Number of features |
|---|---:|
| FHR statistical and quality features | 24 |
| FHR variability features | 5 |
| FHR acceleration and deceleration candidate features | 12 |
| FHR tachycardia and bradycardia proxy features | 8 |
| UA statistical and quality features | 16 |
| UA contraction candidate features | 9 |
| AFM features | 5 |
| FHR-UA relationship features | 2 |
| Additional audit features | 9 |
| **Total signal features** | **90** |

The segment identifier (`sequence_id`) is included in both feature datasets for record matching and traceability.

Doctor disagreement features are stored separately in `doctor_disagreement_features.csv`, which contains five doctor-derived features and the segment identifier.

| Dataset | Rows | Columns |
|---|---:|---:|
| `features.csv` | 3701 | 91 |
| `doctor_disagreement_features.csv` | 3701 | 6 |

Doctor-derived features must not be used as predictor inputs when predicting doctor disagreement.

## 1. Segment Identifier

| Column | Description |
|---|---|
| `sequence_id` | Unique identifier associated with each CTG segment. Used for record matching and traceability. |

`sequence_id` is an identifier, not a predictive feature. It must be excluded from model input matrices.

## 2. FHR Features

FHR represents the fetal heart rate signal.

### 2.1 Statistical and Signal Quality Features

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
| `fhr_pct_diff_gt25` | Percentage of valid consecutive pairs with an absolute difference greater than 25 bpm | % |
| `fhr_pct_below110` | Percentage of valid FHR samples below 110 bpm | % |
| `fhr_pct_110_160` | Percentage of valid FHR samples between 110 and 160 bpm, inclusive | % |
| `fhr_pct_above160` | Percentage of valid FHR samples above 160 bpm | % |
| `fhr_missing_ratio` | Proportion of originally missing FHR samples | Ratio |
| `fhr_interpolated_ratio` | Proportion of segment samples filled by interpolation, including original missing samples and flagged artifacts | Ratio |
| `fhr_raw_outlier_ratio` | Proportion of samples flagged by the raw FHR outlier mask | Ratio |
| `fhr_processed_outlier_ratio` | Proportion of samples flagged by the processed FHR outlier mask | Ratio |

### 2.2 FHR Variability Features

| Feature | Description | Unit |
|---|---|---|
| `fhr_baseline_estimate` | Median of valid FHR samples after excluding processed outliers | bpm |
| `fhr_stv_proxy` | Short-term variability proxy based on consecutive valid sample differences | bpm |
| `fhr_ltv_proxy` | Long-term variability proxy based on percentile ranges within valid 60-second windows | bpm |
| `fhr_low_variability_ratio` | Proportion of evaluable windows with a variability range below 5 bpm | Ratio |
| `fhr_variability_valid_window_count` | Number of windows satisfying the minimum valid-sample requirement | Count |

Calculation notes:

- Processed FHR outliers are excluded.
- A minimum of 120 valid samples is required for segment-level variability estimation.
- Variability windows contain 60 samples.
- A window must contain at least 48 valid samples to be considered evaluable.
- Window variability is estimated using the difference between the 95th and 5th percentiles.
- STV and LTV are approximate research features, not clinically validated variability measurements.
- The 1 Hz sampling assumption prevents reliable reconstruction of beat-to-beat variability.

### 2.3 FHR Acceleration and Deceleration Candidate Features

| Feature | Description | Unit |
|---|---|---|
| `fhr_acc_candidate_count` | Number of detected acceleration candidates | Count |
| `fhr_acc_mean_duration_s` | Mean acceleration candidate duration | Seconds |
| `fhr_acc_max_duration_s` | Maximum acceleration candidate duration | Seconds |
| `fhr_acc_mean_amplitude` | Mean of candidate maximum positive deviations from baseline | bpm |
| `fhr_acc_max_amplitude` | Maximum positive deviation among acceleration candidates | bpm |
| `fhr_acc_total_area` | Sum of positive baseline-relative deviations across acceleration candidates | bpm*s |
| `fhr_dec_candidate_count` | Number of detected deceleration candidates | Count |
| `fhr_dec_mean_duration_s` | Mean deceleration candidate duration | Seconds |
| `fhr_dec_max_duration_s` | Maximum deceleration candidate duration | Seconds |
| `fhr_dec_mean_amplitude` | Mean of candidate maximum downward deviations from baseline | bpm |
| `fhr_dec_max_amplitude` | Maximum downward deviation among deceleration candidates | bpm |
| `fhr_dec_total_area` | Sum of absolute negative baseline-relative deviations across deceleration candidates | bpm*s |

Candidate detection rules:

- The baseline is estimated using the median of valid FHR samples.
- At least 120 valid samples are required.
- Acceleration candidates are contiguous regions at least 15 bpm above the estimated baseline.
- Deceleration candidates are contiguous regions at least 15 bpm below the estimated baseline.
- Candidate duration must be at least 15 seconds and less than 600 seconds.
- Candidates touching segment boundaries or adjacent to invalid samples are excluded.
- Missing samples and processed outliers interrupt candidate regions.
- Deceleration amplitudes and areas are represented as non-negative magnitudes.

#### Selected Event Detection Method: Scenario A

Scenario A is the selected feature extraction method.

It uses the preprocessed FHR signal and excludes samples flagged by the processed FHR outlier mask. Valid interpolated samples remain eligible for event detection.

Two alternative scenarios were evaluated for sensitivity analysis:

| Scenario | Description |
|---|---|
| A | Original algorithm using preprocessed FHR and excluding processed outliers |
| B | Scenario A with candidates containing more than 20% interpolated samples excluded |
| C | Event detection using observed samples only, excluding interpolated samples and processed outliers |

Only Scenario A is used to generate the final signal feature dataset.

Scenarios B and C are retained for methodological sensitivity analysis and are not used as alternative predictor datasets.

#### Event Detection Sensitivity Results

| Scenario | Acceleration candidates | Deceleration candidates |
|---|---:|---:|
| A | 2745 | 2827 |
| B | 2590 | 1221 |
| C | 2074 | 398 |

The comparison demonstrates that candidate counts, particularly deceleration counts, are sensitive to interpolation handling.

In Scenario A, 373 acceleration candidates and 2367 deceleration candidates contain interpolated samples.

These results identify a methodological limitation. They do not establish that any scenario is clinically more accurate because independent event-level clinical annotations are unavailable.

#### Missing Value Handling

For evaluable segments without detected candidates:

- Candidate count is zero.
- Total candidate area is zero.
- Mean and maximum duration are NaN.
- Mean and maximum amplitude are NaN.

For non-evaluable segments, candidate features are represented as NaN.

### 2.4 FHR Tachycardia and Bradycardia Proxy Features

| Feature | Description | Unit |
|---|---|---|
| `fhr_tachy_total_duration_s` | Total duration of valid FHR samples above 160 bpm | Seconds |
| `fhr_tachy_longest_duration_s` | Duration of the longest continuous region above 160 bpm | Seconds |
| `fhr_tachy_runs_ge60s` | Number of continuous regions above 160 bpm lasting at least 60 seconds | Count |
| `fhr_tachy_runs_ge600s` | Number of continuous regions above 160 bpm lasting at least 600 seconds | Count |
| `fhr_brady_total_duration_s` | Total duration of valid FHR samples below 110 bpm | Seconds |
| `fhr_brady_longest_duration_s` | Duration of the longest continuous region below 110 bpm | Seconds |
| `fhr_brady_runs_ge60s` | Number of continuous regions below 110 bpm lasting at least 60 seconds | Count |
| `fhr_brady_runs_ge600s` | Number of continuous regions below 110 bpm lasting at least 600 seconds | Count |

Calculation notes:

- Processed FHR outliers are excluded.
- Valid interpolated samples remain eligible.
- At least 120 valid samples are required.
- Missing and invalid samples interrupt continuous threshold-based regions.
- Evaluable segments without qualifying regions receive zero-valued duration and count features.
- Non-evaluable segments receive NaN values.

These features describe threshold-based FHR patterns. They are not confirmed clinical diagnoses of tachycardia or bradycardia.

## 3. UA Features

UA represents the uterine activity signal.

### 3.1 Statistical and Signal Quality Features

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
| `ua_interpolated_ratio` | Proportion of segment samples filled by interpolation | Ratio |

UA constant-region features are calculated from the original signal.

They describe flat or unchanging signal sections and must not be interpreted as confirmed uterine contractions.

### 3.2 UA Contraction Candidate Features

| Feature | Description | Unit |
|---|---|---|
| `ua_candidate_count` | Number of detected UA peak candidates | Count |
| `ua_candidate_prominence_mean` | Mean prominence of detected candidates | Dataset units |
| `ua_candidate_prominence_max` | Maximum prominence of detected candidates | Dataset units |
| `ua_candidate_prominence_std` | Standard deviation of candidate prominences | Dataset units |
| `ua_candidate_width_mean_s` | Mean candidate width measured at half prominence | Seconds |
| `ua_candidate_width_max_s` | Maximum candidate width measured at half prominence | Seconds |
| `ua_candidate_width_std_s` | Standard deviation of candidate widths | Seconds |
| `ua_candidate_interval_mean_s` | Mean interval between consecutive candidates within the same valid signal region | Seconds |
| `ua_candidate_interval_std_s` | Standard deviation of intervals between consecutive candidates within the same valid signal region | Seconds |

#### Candidate Detection Method

UA candidate detection is performed on the original UA signal to avoid introducing interpolation-generated peak candidates.

The method uses:

- Contiguous finite signal regions containing at least 15 samples.
- Savitzky-Golay smoothing with a window length of 11 samples and polynomial order 2.
- A centered rolling 20th-percentile local baseline with a window length of 181 samples.
- Peak detection on the baseline-adjusted signal.
- Minimum peak prominence of 8 dataset units.
- Minimum peak separation of 30 samples.
- Minimum peak width of 10 samples.
- Exclusion of candidates near sustained saturation regions.

Saturation screening identifies regions with values at or above 99.5 lasting at least five samples. Candidates near these regions are excluded using the implemented neighborhood rule.

Candidate widths are measured at half prominence and must not be interpreted as confirmed physiological contraction durations.

#### Missing Value Handling

- A segment without a sufficiently long valid signal region is non-evaluable.
- All nine UA candidate features are NaN for non-evaluable segments.
- An evaluable segment without candidates receives a candidate count of zero.
- Prominence and width statistics are NaN when no candidates are detected.
- Interval statistics are NaN when no valid within-region candidate intervals are available.
- Missing values are not replaced with zero.

#### Full Dataset Results

| UA candidate status | Number of segments |
|---|---:|
| With candidates | 3342 |
| Without candidates | 358 |
| Non-evaluable | 1 |
| **Total** | **3701** |

A total of 14,156 UA candidates were detected.

The fully missing UA segment has `sequence_id = 3697`.

UA candidates are exploratory signal-analysis results. No independent contraction annotations are available for clinical validation.

## 4. AFM Features

AFM represents the fetal movement signal.

| Feature | Description | Unit |
|---|---|---|
| `afm_missing_ratio` | Proportion of missing AFM samples | Ratio |
| `afm_valid_count` | Number of non-missing AFM samples | Count |
| `afm_std` | Standard deviation of valid AFM values | Dataset units |
| `afm_unique_count` | Number of unique valid AFM values | Count |
| `afm_is_constant` | Indicates whether all valid AFM values are identical (1 = constant, 0 = variable) | Binary |

If a segment contains no valid AFM samples:

- `afm_missing_ratio` is 1.
- `afm_valid_count` is 0.
- `afm_unique_count` is 0.
- `afm_std` is NaN.
- `afm_is_constant` is NaN.

AFM is not interpolated during preprocessing.

The dataset has approximately 83.62% missing AFM samples. All observed AFM values are equal to 60.

| AFM status | Number of segments |
|---|---:|
| One unique valid value | 3695 |
| No valid values | 6 |
| More than one unique valid value | 0 |

AFM features are retained primarily to describe signal availability and quality.

The observed AFM values do not provide meaningful movement variability information. Their physiological interpretation cannot be established from the observed values alone.

## 5. FHR-UA Relationship Features

These features describe the statistical relationship between fetal heart rate and uterine activity.

| Feature | Description | Unit |
|---|---|---|
| `fhr_ua_valid_pair_count` | Number of corresponding time points where both FHR and UA have valid values | Count |
| `fhr_ua_correlation` | Pearson correlation between FHR and UA at paired valid time points | Correlation coefficient |

The correlation describes a statistical association and does not establish a causal relationship.

The correlation is undefined when there are insufficient valid pairs or when either signal has no variability.

Undefined correlations are represented as NaN.

## 6. Doctor Disagreement Features

These features are derived from the three doctor ratings in the dataset and stored separately from signal-derived predictors.

| Feature | Description | Unit |
|---|---|---|
| `doctor_score_range` | Difference between the maximum and minimum doctor ratings | Rating scale |
| `doctor_score_std` | Population standard deviation of the three doctor ratings (ddof=0) | Rating scale |
| `doctor1_doctor2_diff` | Absolute difference between doctor 1 and doctor 2 ratings | Rating scale |
| `doctor1_doctor3_diff` | Absolute difference between doctor 1 and doctor 3 ratings | Rating scale |
| `doctor2_doctor3_diff` | Absolute difference between doctor 2 and doctor 3 ratings | Rating scale |

Pairwise differences are calculated using absolute values and do not preserve the direction of rating differences.

The descriptive `doctor_score_std` feature uses population standard deviation. It must not be confused with an official modeling target defined using sample standard deviation (ddof=1).

### Target Leakage Prevention

Doctor-derived features must not be used as predictor inputs when the modeling objective is to predict doctor disagreement or a target derived from doctor ratings.

They directly encode information about expert ratings and can cause target leakage.

They may be retained for:

- Descriptive disagreement analysis.
- Statistical association analysis.
- Target construction where appropriate.

The official modeling targets must follow the experiment's separately defined target construction protocol.

## 7. Calculation Notes

- Each segment contains 1,024 samples.
- Time-based features use the 1 Hz sampling assumption.
- Consecutive-sample differences are calculated only when both adjacent samples are valid.
- Missing values are excluded from signal statistical calculations.
- FHR and UA interpolation is limited to internal missing gaps of at most 14 samples.
- Longer missing gaps and boundary gaps remain missing.
- AFM is preserved without interpolation.
- Raw FHR values outside 50-210 bpm and abrupt changes greater than 25 bpm are flagged as artifact candidates and converted to NaN before interpolation.
- Raw and processed FHR outlier masks are retained separately.
- UA constant regions are identified from the original signal.
- Missing values separate constant regions.
- UA candidate detection uses the original UA signal.
- FHR event detection uses Scenario A.
- Missingness and interpolation ratios range from 0 to 1.
- Percentage-based features range from 0 to 100.
- UA and AFM measurements are expressed in dataset units.
- No unverified physical unit is assigned to UA or AFM.
- `sequence_id` is used for record matching, not as a predictor.

## 8. Data Quality Considerations

### 8.1 Missing Values

Missing feature values are intentionally preserved.

A zero-valued feature indicates an evaluated quantity with a value of zero. NaN indicates an unavailable or undefined quantity.

These two cases must not be treated as equivalent.

One segment (`sequence_id = 3697`) contains no valid UA samples. Its UA candidate features are therefore NaN.

### 8.2 AFM Limitations

AFM has extensive missingness and constant observed values.

AFM variability features have limited discriminatory information and should be assessed during training-fold feature selection.

### 8.3 FHR Interpolation Sensitivity

Interpolation can influence FHR variability and event candidate measurements.

The sensitivity analysis demonstrates that deceleration candidate counts are particularly sensitive to interpolation handling.

Scenario A is retained as the selected extraction method, and this sensitivity is documented as a limitation.

### 8.4 UA Candidate Limitations

UA candidate detection may identify signal artifacts, broad peaks, or non-physiological patterns.

Candidate prominence and width describe signal morphology rather than clinically confirmed contraction characteristics.

## 9. Modeling Considerations

For predictive modeling:

- Exclude `sequence_id` from predictor matrices.
- Exclude doctor-derived features from predictor inputs.
- Use the 90 signal-derived features as candidate predictors.
- Apply source-record-group-aware data splitting.
- Do not rely on the original benchmark split as a leakage-free partition.
- Fit imputation, scaling, and feature selection using training data only.
- Apply fitted preprocessing transformations to validation and test data without refitting.
- Assess constant and near-constant features within training folds.
- Preserve the distinction between missing values and observed zeros.
- Keep target construction separate from predictor feature selection.
- Do not use full-dataset exploratory correlations to select predictors for held-out evaluation.

The dataset contains 1,357 source-record groups. The original benchmark partition contains 278 groups appearing in more than one split.

Group-aware evaluation is therefore required to reduce leakage between related segments.

## 10. Validation and Reproducibility

Feature extraction uses shared event detection functions in `src/event_detection.py`.

The following scripts support reproducibility and validation:

| Script | Purpose |
|---|---|
| `src/load_data.py` | Dataset loading and preparation |
| `src/preprocessing.py` | Signal preprocessing and quality masks |
| `src/feature_extraction.py` | Signal feature extraction and descriptive analyses |
| `src/event_detection.py` | Shared FHR and UA event detection functions |
| `src/additional_features.py` | Nine additional audit features |
| `src/quality_analysis.py` | Raw signal quality assessment |
| `src/visualize_events.py` | Event visualization and CSV consistency checks |
| `src/analyze_event_quality.py` | Event-level quality and interpolation sensitivity analysis |
| `src/compare_event_detection.py` | Comparison of Scenarios A, B, and C |
| `src/visualize_features.py` | Feature visualization |

Validation results:

- Signal feature dataset: 3,701 rows and 91 columns.
- Signal-derived features: 90.
- Doctor disagreement dataset: 3,701 rows and 6 columns.
- Ten randomly selected event visualization cases.
- Three extreme event visualization cases.
- All 13 event visualization CSV consistency checks passed.
- Scenario A comparison against the final feature dataset passed.
- UA candidate count consistency between the feature dataset and the full-dataset UA report passed.
- The UA reporting correction did not modify the original 81 signal features.

These checks establish computational consistency and reproducibility. They do not establish clinical event detection accuracy.

## 11. Limitations

The dataset is analyzed using a 1 Hz sampling assumption. Features requiring higher-frequency beat-to-beat information cannot be reliably reconstructed from this resolution.

The FHR baseline estimate is a statistical approximation rather than a clinically established baseline.

STV and LTV features are research proxies and are not equivalent to clinically validated variability measurements.

FHR acceleration and deceleration candidates are algorithmically detected events without independent clinical annotations.

FHR event detection is sensitive to interpolation, particularly for deceleration candidates.

Tachycardia and bradycardia features describe threshold-based signal patterns and are not clinical diagnoses.

UA candidates are exploratory peak-based signal measurements and are not clinically validated contraction annotations.

AFM features have limited interpretability because of extensive missingness and constant observed values.

The extracted features are intended for research and downstream data analysis. They do not independently establish clinical diagnoses.


## Additional First-Week Audit Features

| Feature | Description |
|---|---|
| `fhr_longest_missing_s` | Longest consecutive raw FHR NaN interval in seconds. |
| `ua_longest_missing_s` | Longest consecutive raw UA NaN interval in seconds. |
| `afm_longest_missing_s` | Longest consecutive raw AFM NaN interval in seconds. |
| `fhr_raw_invalid_count` | Count of finite raw FHR samples outside 50-210 bpm. |
| `fhr_raw_jump_count` | Count of adjacent finite FHR differences greater than 25 bpm. |
| `fhr_raw_artifact_count` | Count of samples in the union of invalid and jump masks. |
| `fhr_event_excluded_baseline` | Median FHR excluding processed outliers and Scenario A event intervals. |
| `fhr_ua_coincident_dec_count` | Count of evaluable deceleration candidates containing a UA candidate peak. |
| `fhr_ua_coincident_dec_ratio` | Proportion of evaluable decelerations containing a UA candidate peak. |


The original 81 feature definitions are retained. Their values are recalculated after global FHR cleaning.
The extended dataset contains 90 signal features
and one sequence identifier (3701 x 91).

Five doctor-derived features remain separate.

The event-excluded baseline requires at least
120 remaining valid samples.

UA coincidence requires at least 80% observed
UA coverage during a deceleration candidate.

The coincidence ratio is undefined when no
evaluable deceleration candidates exist.

These measurements are exploratory proxies,
not clinically validated event classifications.


## 12. Final Global FHR Cleaning Update

The current feature dataset is generated using Scenario A
after global FHR artifact cleaning.

### Final Feature Distribution

| Channel | Features |
|---|---:|
| FHR | 54 |
| UA | 26 |
| AFM | 6 |
| FHR-UA | 4 |
| Total signal features | 90 |
| Separate doctor-derived features | 5 |
| Total extracted features | 95 |

The sequence identifier is not counted as a feature.

### Raw and Processed Feature Semantics

- Raw missingness and artifact counts describe the original signal.
- Raw FHR outlier ratios use the range-based mask.
- Raw artifact counts use the union of range violations and abrupt jumps.
- FHR statistical features use the globally cleaned signal.
- Interpolation ratios include filled original gaps and flagged artifacts.
- UA and AFM feature values remain unchanged.
- Processed FHR range-based outlier counts are zero.
- This does not guarantee that every processed adjacent difference
  is at most 25 bpm.

### Additional Feature Interpretation

The longest missing interval features use raw NaN intervals.

The event-excluded baseline is an exploratory median-based
measurement, not a clinically established baseline.

The UA-deceleration coincidence features measure temporal
overlap with detected UA candidate peaks.

At least 80% observed UA coverage is required within a
deceleration candidate.

If no deceleration candidates exist and UA is evaluable,
the coincidence count is zero and the ratio is NaN.

These features do not establish physiological causation.

### Final Validation

- Feature dataset: 3701 rows and 91 columns.
- Unique segment identifiers: PASS.
- Unique feature columns: PASS.
- Infinite values: none.
- Finite processed FHR values outside 50-210 bpm: none.
- Changed signal features after cleaning: 49.
- Unchanged signal features: 41.
- UA and AFM feature preservation: PASS.
- Official target and fold identifier alignment: PASS.
- Source group alignment: PASS.
- Outer folds checked: 15.
- Inner folds checked: 45.
- Source group overlap: zero.

Scenario A remains the selected feature extraction method.
Scenarios B and C are retained only for sensitivity analysis.
