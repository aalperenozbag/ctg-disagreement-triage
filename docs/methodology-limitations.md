# Methodology and Limitations

## 1. Dataset Description

This project uses the Fırat CTG dataset for exploratory signal
processing, data-quality assessment, feature extraction, and
doctor disagreement analysis.

The dataset contains:

- 3,701 CTG segments.
- 1,024 samples per segment.
- 1,357 source record groups.
- Three signal channels: FHR, UA, and AFM.
- Three individual doctor assessments.

Time-based calculations use a sampling frequency assumption
of 1 Hz, corresponding to one sample per second.

Each segment contains approximately 17 minutes of signal data.

## 2. Dataset Loading and Validation

The original dataset was loaded and inspected using Python,
NumPy, and Pandas.

Signal arrays were converted into numerical representations,
with unavailable observations represented as NaN.

The following properties were checked:

- Number of segments.
- Signal dimensions.
- Missing observations.
- Signal value ranges.
- Metadata structure.
- Segment identifiers.
- Source record groups.
- Original dataset split information.

Each signal channel contains 3,701 segments with 1,024 samples
per segment.

The loaded dataset was serialized using Python pickle format
for subsequent analysis.

The segment identifier, sequence_id, is preserved throughout
the pipeline to support record matching and traceability.

## 3. Signal Quality Analysis

Signal quality was examined separately for FHR, UA, and AFM.

The analysis included:

- Missing sample ratios.
- Zero and invalid-value inspection.
- Consecutive missing intervals.
- Segment-level signal quality.
- Abrupt FHR changes.
- Constant-region analysis.
- Relationships between signal quality and doctor disagreement.

Missingness was evaluated before interpolation to preserve
information about original signal quality.

### 3.1 Missingness

| Signal | Missing samples | Missing ratio |
|---|---:|---:|
| FHR | 213375 | 5.63% |
| UA | 70889 | 1.87% |
| AFM | 3169035 | 83.62% |

### 3.2 FHR Quality Findings

| Quality indicator | Count |
|---|---:|
| Zero-valued samples | 0 |
| Samples below 50 bpm | 0 |
| Samples above 210 bpm | 958 |
| Adjacent-sample changes greater than 25 bpm | 2959 |

These indicators identify potentially suspicious observations
and abrupt changes.

They are signal-quality indicators rather than independently
validated artifact annotations.

### 3.3 UA Quality Findings

The original UA signal contains substantial constant regions
and occasional missing observations.

- One segment contains no valid UA observations.
- Thirty-eight segments contain only one unique valid UA value.
- No negative UA observations were identified.

The completely missing UA segment has sequence_id 3697.

### 3.4 AFM Quality Findings

All non-missing AFM observations in the released dataset have
the same value of 60.

| AFM segment status | Count |
|---|---:|
| One unique valid value | 3695 |
| No valid observations | 6 |
| More than one unique valid value | 0 |

The physiological meaning of the constant value cannot be
established from the observed data alone.

AFM features are therefore retained primarily as indicators
of signal availability and quality rather than meaningful
fetal movement variability.

## 4. Preprocessing

### 4.1 Missing-Value Handling

Before interpolation, raw FHR artifact candidates are converted to NaN in a working copy of the signal.

Short internal missing intervals in FHR and UA were filled
using linear interpolation with valid finite endpoints.

Only internal gaps containing at most 14 consecutive missing
samples were interpolated.

Longer gaps were preserved as NaN.

Leading and trailing missing intervals were not extrapolated.

AFM was preserved without interpolation.

| Signal | Original missing samples | Remaining missing samples | Interpolated samples |
|---|---:|---:|---:|
| FHR | 213375 | 78356 | 138902 |
| UA | 70889 | 46802 | 24087 |
| AFM | 3169035 | 3169035 | 0 |

The FHR interpolation total includes 3416 flagged artifacts and 135486 originally missing samples.

Interpolation does not reconstruct the original physiological
measurements. It provides estimated values for short gaps.

### 4.2 Signal Quality Masks

The preprocessing pipeline retains 18 masks.

| Mask | Purpose |
|---|---|
| fhr_raw_outliers | FHR values outside the selected range before interpolation |
| fhr_interpolated | FHR samples filled by interpolation |
| fhr_interpolated_outliers | Interpolated FHR samples flagged as outliers |
| fhr_processed_outliers | FHR outliers after interpolation |
| fhr_missing | Originally missing FHR samples |
| ua_missing | Originally missing UA samples |
| afm_missing | Originally missing AFM samples |
| fhr_zero | Zero-valued FHR observations |
| fhr_below50 | FHR observations below 50 bpm |
| fhr_above210 | FHR observations above 210 bpm |
| fhr_jumps_gt25 | Abrupt adjacent FHR changes greater than 25 bpm |
| fhr_raw_artifacts | Union of raw range violations and abrupt jumps |
| fhr_artifacts_interpolated | Flagged artifacts filled by interpolation |
| fhr_artifacts_remaining_nan | Flagged artifacts remaining NaN |
| ua_negative | Negative UA observations |
| afm_negative | Negative AFM observations |
| ua_constant_ge10s | Samples belonging to UA constant regions of at least 10 seconds |
| afm_constant_ge10s | Samples belonging to AFM constant regions of at least 10 seconds |

FHR values below 50 bpm or above 210 bpm are flagged
as suspicious observations.

The masks preserve original and processed signal quality. Flagged FHR artifact samples are replaced with NaN before short-gap interpolation. The original raw dataset remains unchanged.

### 4.3 FHR Outlier Results

| Indicator | Count |
|---|---:|
| Raw FHR outliers | 958 |
| Interpolated FHR outliers | 0 |
| Processed FHR outliers | 0 |

Selected variability and event detection functions explicitly
exclude processed FHR outliers.

The distinction between original and interpolation-related
outliers is retained for quality assessment.

### 4.4 UA Signal Handling

UA short internal missing intervals were interpolated using
the same short-gap interpolation policy.

Constant-region analysis and UA candidate detection use
the original UA signal.

Repeated values were not automatically removed because
constant regions do not necessarily indicate invalid
measurements.

## 5. Feature Extraction

A total of 90 signal-derived segment-level features were
extracted.

| Feature group | Number |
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
| Total signal features | 90 |

The signal feature dataset contains:

- 3,701 rows.
- 90 signal-derived features.
- One segment identifier.
- 91 columns in total.

Output:

data/processed/features.csv

Five additional doctor-derived features are stored separately.

Output:

data/processed/doctor_disagreement_features.csv

The doctor feature dataset contains 3,701 rows and six columns,
including sequence_id.

Detailed feature definitions are provided in
docs/feature-dictionary.md.

### 5.1 FHR Statistical Features

FHR statistical features describe:

- Central tendency.
- Dispersion.
- Percentile distributions.
- Consecutive-sample differences.
- Threshold-based percentages.
- Missingness.
- Interpolation.
- Outlier ratios.

### 5.2 FHR Variability Features

Five additional variability-related features were extracted:

- Baseline estimate.
- Short-term variability proxy.
- Long-term variability proxy.
- Low-variability ratio.
- Number of evaluable variability windows.

The baseline is estimated using the median of valid FHR
observations after excluding processed outliers.

A minimum of 120 valid samples is required.

The variability analysis uses 60-sample windows containing
at least 48 valid observations.

Window variability is estimated using the difference between
the 95th and 5th percentiles.

Windows with a variability range below 5 bpm contribute
to the low-variability ratio.

These features are statistical research proxies and are
not equivalent to clinically validated STV, LTV, or
baseline variability measurements.

### 5.3 FHR Acceleration and Deceleration Candidates

Acceleration and deceleration candidates are identified
relative to the estimated FHR baseline.

The detection method uses:

- Preprocessed FHR observations.
- Exclusion of processed FHR outliers.
- A minimum of 120 valid samples.
- Baseline-relative deviations of at least 15 bpm.
- Continuous candidate durations of at least 15 seconds
  and less than 600 seconds.
- Exclusion of candidates touching segment boundaries
  or adjacent to invalid observations.

For each event type, six features are extracted:

- Candidate count.
- Mean duration.
- Maximum duration.
- Mean amplitude.
- Maximum amplitude.
- Total baseline-relative area.

Acceleration and deceleration candidates are algorithmic
signal patterns rather than clinically confirmed events.

### 5.4 Tachycardia and Bradycardia Proxy Features

Threshold-based FHR regions are identified using:

- FHR above 160 bpm.
- FHR below 110 bpm.

For each threshold, four features are extracted:

- Total duration.
- Longest continuous duration.
- Number of regions lasting at least 60 seconds.
- Number of regions lasting at least 600 seconds.

Missing samples and processed outliers interrupt continuous
regions.

These features describe signal patterns and do not establish
clinical tachycardia or bradycardia diagnoses.

### 5.5 UA Statistical and Quality Features

UA features describe:

- Central tendency.
- Dispersion.
- Percentile distributions.
- Consecutive-sample differences.
- Constant-region counts and durations.
- Missingness.
- Interpolation ratios.

### 5.6 UA Candidate Detection

UA peak candidates are identified using the original signal.

The method includes:

- Contiguous valid regions of at least 15 samples.
- Savitzky-Golay smoothing with an 11-sample window
  and polynomial order 2.
- A centered rolling 20th-percentile local baseline
  with a 181-sample window.
- Peak detection on the baseline-adjusted signal.
- Minimum peak prominence of 8 dataset units.
- Minimum peak separation of 30 samples.
- Minimum peak width of 10 samples.
- Screening of candidates near sustained saturation.

Saturation screening uses values at or above 99.5 lasting
at least five samples.

Nine UA candidate features describe candidate counts,
prominences, widths, and within-region intervals.

Candidate widths are measured at half prominence.

These widths are signal morphology measurements and must
not be interpreted as confirmed physiological contraction
durations.

### 5.7 AFM Features

The original five AFM features describe:

- Missing sample ratio.
- Valid sample count.
- Standard deviation.
- Unique valid value count.
- Constant-value status.

Because all observed AFM values are identical, these features
primarily characterize signal availability and quality.

### 5.8 FHR-UA Relationship Features

The original two cross-channel features are:

- Number of paired valid FHR and UA observations.
- Pearson correlation between paired valid observations.

Undefined correlations are preserved as NaN.

Correlation describes statistical association and does
not establish a causal relationship.

## 6. Constant-Region Analysis

UA constant regions were identified using consecutive
samples with identical values.

Missing observations were treated as boundaries between
constant regions.

The original analysis identified:

- 1,306,554 total constant regions.
- 47,044 regions lasting at least 10 seconds.
- 8,191 regions lasting at least 30 seconds.
- 2,688 regions lasting at least 60 seconds.
- 34 segments with entirely constant UA signals.

The 34 entirely constant segments represent approximately
0.92% of all segments.

This count is distinct from the 38 segments containing
only one unique valid UA value, which may also contain
missing observations.

Constant regions were documented as potential signal-quality
concerns rather than automatically removed.

## 7. FHR Event Detection Sensitivity Analysis

Three scenarios were evaluated to examine the effect
of interpolation on FHR event detection.

### 7.1 Scenario A: Original Method

Scenario A uses the preprocessed FHR signal and excludes
processed FHR outliers.

Valid interpolated samples remain eligible for detection.

Scenario A is the selected method used to generate the
final 90-feature dataset.

### 7.2 Scenario B: Interpolation-Based Candidate Filtering

Scenario B starts with candidates detected under Scenario A.

Candidates containing more than 20% interpolated samples
are excluded.

### 7.3 Scenario C: Observed Samples Only

Scenario C excludes interpolated samples and processed
outliers before event detection.

The baseline is recalculated using the remaining valid
observations.

Consequently, Scenario C can change both the estimated
baseline and the detected candidate regions.

### 7.4 Comparison Results

| Scenario | Acceleration candidates | Deceleration candidates |
|---|---:|---:|
| A | 2745 | 2827 |
| B | 2590 | 1221 |
| C | 2074 | 398 |

Percentage changes relative to Scenario A:

| Scenario | Acceleration change | Deceleration change |
|---|---:|---:|
| B | -5.65% | -56.81% |
| C | -24.44% | -85.92% |

Scenario A candidate interpolation results:

| Event type | Total candidates | Candidates containing interpolation | Percentage |
|---|---:|---:|---:|
| Acceleration | 2745 | 373 | 13.59% |
| Deceleration | 2827 | 2367 | 83.73% |

The comparison demonstrates substantial sensitivity of
deceleration candidate counts to interpolation handling.

However, a lower candidate count does not establish
greater clinical accuracy.

Excluding interpolated observations may reduce artificial
patterns but may also interrupt genuine physiological
events.

Independent clinical event annotations would be required
to evaluate detection accuracy.

### 7.5 Final Method Selection

Scenario A was retained following the project team's
methodological decision.

Scenarios B and C are preserved exclusively for
sensitivity analysis.

The final features.csv dataset contains Scenario A
event features.

The alternative scenarios do not replace the selected
feature extraction method.

## 8. UA Candidate Quality Analysis

The full-dataset UA analysis produced the following results:

| Segment status | Count |
|---|---:|
| With candidates | 3342 |
| Without candidates | 358 |
| Non-evaluable | 1 |
| Total | 3701 |

A total of 14,156 UA candidates were detected.

Among these candidates:

- 658 candidate peaks occurred within constant regions.
- 37 candidates had widths greater than 120 seconds.
- Four candidates had widths greater than 300 seconds.

The maximum candidate width was approximately 570.59 seconds.

These findings indicate that the peak detection algorithm
can identify broad or potentially non-physiological patterns.

The candidates were not automatically removed solely on
the basis of these exploratory findings.

No independent contraction annotations were identified
in the available metadata.

Consequently, UA candidate detection is treated as an
exploratory signal morphology method.

## 9. Doctor Disagreement Analysis

Five doctor-derived descriptive features were calculated:

- Doctor score range.
- Population standard deviation of doctor scores.
- Absolute difference between doctors 1 and 2.
- Absolute difference between doctors 1 and 3.
- Absolute difference between doctors 2 and 3.

These features are stored separately from signal-derived
predictors.

Pairwise differences are absolute rather than signed
differences.

The descriptive standard deviation uses ddof=0.

It must not be confused with an official modeling target
defined using sample standard deviation with ddof=1.

The observed ratings show a consistent ordering:

- Doctor 2 has the lowest rating in all 3,701 segments.
- Doctor 3 has the highest rating in all 3,701 segments.

This pattern indicates systematic differences in rating
levels.

It does not independently establish which doctor is more
accurate or whether any doctor is clinically biased.

Doctor-derived features must not be used as predictor
inputs when predicting doctor disagreement.

## 10. Statistical Analysis and Visualization

Exploratory analyses were performed to examine:

- FHR statistical distributions.
- UA statistical distributions.
- Missingness patterns.
- Constant-region durations.
- Signal-quality relationships.
- Doctor disagreement relationships.
- Event candidate distributions.
- Interpolation sensitivity.
- UA candidate quality.

Spearman correlation was used to examine monotonic
relationships between signal features and disagreement
measures.

Selected signal-quality analyses also used Kruskal-Wallis
tests and post-hoc comparisons.

Correlation results are descriptive associations rather
than evidence of causation.

Missingness and interpolation ratios are related. Interpolation fills eligible original missing samples and flagged FHR artifact samples.

Full-dataset exploratory analyses must not be used to
select predictors for held-out model evaluation.

Related segments within source record groups may also
violate independence assumptions of conventional
segment-level statistical tests.

Statistical significance should therefore be interpreted
cautiously.

## 11. Computational Validation

Shared event detection functions are implemented in:

src/event_detection.py

The same detection functions are used for feature
extraction and event visualization.

Validation included:

- Ten randomly selected event visualization cases.
- Three extreme event visualization cases.
- Comparison of plotted event features with features.csv.
- Scenario A feature consistency checks.
- UA candidate count consistency checks.
- Segment identifier alignment checks.
- Duplicate identifier inspection.
- Infinite-value inspection.

All 13 event visualization CSV consistency checks passed.

Scenario A comparison against the final feature dataset
passed.

The UA full-dataset candidate report was corrected to
distinguish non-evaluable segments from evaluable segments
without detected candidates.

The corrected report agrees with the UA candidate counts
stored in features.csv.

Exact dataframe comparison confirmed that the reporting
correction did not modify the original 81 signal features.

These checks establish computational consistency rather
than clinical detection accuracy.

## 12. Missing Feature Values

Missing feature values are intentionally preserved.

Zero and NaN have different meanings.

For evaluable segments without detected FHR candidates:

- Candidate counts are zero.
- Total candidate areas are zero.
- Duration and amplitude statistics are NaN.

For evaluable UA segments without candidates:

- Candidate count is zero.
- Prominence, width, and interval statistics are NaN.

For non-evaluable segments, corresponding candidate
features are NaN.

The completely missing UA segment, sequence_id 3697,
is classified as non-evaluable rather than as a segment
without candidates.

Missing values must be handled appropriately within the
downstream training pipeline.

## 13. Source Group Leakage and Modeling Considerations

The dataset contains 1,357 source record groups.

The original benchmark split contains:

| Split | Number of segments |
|---|---:|
| Train | 2368 |
| Validation | 592 |
| Test | 741 |

A total of 278 source record groups appear in more than
one original benchmark split.

Segments from the same source record may share signal
characteristics.

Using the original benchmark split without accounting
for source groups can therefore introduce information
leakage.

Downstream evaluation must use source-record-group-aware
partitions.

Additional modeling requirements include:

- Exclude sequence_id from predictor matrices.
- Exclude doctor-derived features from predictor inputs.
- Keep target construction separate from feature extraction.
- Use the experiment's official group-aware folds.
- Fit imputation and scaling using training data only.
- Perform feature selection within training folds.
- Assess constant and near-constant features within
  training folds.
- Apply fitted transformations to validation and test
  data without refitting.
- Determine data-dependent target thresholds using
  the appropriate training partition.

The current feature extraction work does not establish
model performance or clinical predictive validity.

## 14. Methodological Limitations

### 14.1 Sampling Frequency

The analysis uses a 1 Hz sampling assumption.

This resolution does not provide the beat-to-beat interval
information required for reliable clinical STV calculation.

The extracted STV and LTV proxies are descriptive
research measurements.

They must not be presented as equivalent to clinically
validated beat-to-beat variability.

### 14.2 Baseline Estimation

The median-based FHR baseline is a statistical approximation.

It does not reproduce a complete clinical baseline
assessment procedure.

### 14.3 Missing Data and Interpolation

Interpolation provides estimated rather than observed
physiological measurements.

It may influence statistical features, variability
measurements, and event candidate detection.

The sensitivity analysis demonstrates particularly
strong effects on deceleration candidate counts.

### 14.4 FHR Event Validation

Acceleration and deceleration candidates have not been
validated against independent clinical event annotations.

Threshold-based rate features do not establish clinical
tachycardia or bradycardia diagnoses.

### 14.5 UA Candidate Validation

UA peak candidates may include artifacts, broad peaks,
or non-physiological signal patterns.

Candidate widths and prominences describe signal
morphology rather than clinically confirmed contraction
characteristics.

### 14.6 UA Measurement Units

The physical measurement unit of UA values has not been
established from the available dataset information.

UA features are reported in dataset units.

### 14.7 AFM Signal Limitation

The observed AFM values are constant at 60, with extensive
missingness.

Meaningful physiological movement variability cannot
be established from this representation.

The underlying device measurements and encoding would
require further investigation.

### 14.8 Segment-Level Analysis

Individual segments must not automatically be treated
as independent patient-level observations.

Source-record grouping must be respected during
predictive evaluation.

### 14.9 Statistical Interpretation

Exploratory correlations and statistical significance
do not establish causal relationships.

Related segments, multiple comparisons, missingness,
and signal-quality dependencies may influence results.

### 14.10 Clinical Interpretation

This work focuses on exploratory data analysis,
signal processing, and feature extraction.

The extracted features are not independently sufficient
for clinical classification or diagnosis.

Clinical interpretation requires appropriate clinical
context, validated methods, and expert assessment.

## 15. Reproducibility

The main pipeline components are:

| Script | Purpose |
|---|---|
| src/load_data.py | Dataset loading and preparation |
| src/preprocessing.py | Signal preprocessing and quality masks |
| src/feature_extraction.py | Feature extraction and descriptive analysis |
| src/event_detection.py | Shared event detection functions |
| src/additional_features.py | Additional audit features |
| src/quality_analysis.py | Raw signal quality assessment |
| src/visualize_features.py | Feature visualization |
| src/visualize_events.py | Event visualization and consistency checks |
| src/analyze_event_quality.py | Event-level quality analysis |
| src/compare_event_detection.py | Scenario sensitivity analysis |

The principal generated datasets are:

- data/processed/features.csv
- data/processed/doctor_disagreement_features.csv

Supporting reports include:

- reports/event_validation/
- reports/event_quality/
- reports/event_comparison/
- reports/ua_full_dataset_analysis/
- reports/ua_contraction_candidates/
- reports/ua_inspection/
- reports/doctor_disagreement_signal_correlations.csv

The feature dictionary provides detailed descriptions
of all 90 signal features and five doctor-derived features.

## 16. Reference

Ayres-de-Campos, D., Spong, C. Y., Chandraharan, E.,
& FIGO Intrapartum Fetal Monitoring Expert Consensus
Panel. (2015). FIGO consensus guidelines on intrapartum
fetal monitoring: Cardiotocography.
International Journal of Gynecology & Obstetrics,
131(1), 13-24.

https://doi.org/10.1016/j.ijgo.2015.06.020

The FIGO guideline provides clinical context for FHR
baseline, variability, and event interpretation.

The algorithms implemented in this project are exploratory
research approximations and do not claim to reproduce
the complete FIGO clinical assessment procedure.

## 17. Global FHR Artifact Cleaning

### 17.1 Artifact Definition

Raw missing observations, range violations and abrupt
changes are distinct quality indicators.

Finite FHR values below 50 bpm or above 210 bpm are
range-based artifact candidates.

An abrupt change is an absolute difference greater than
25 bpm between adjacent finite FHR samples.

The second sample of each qualifying pair is flagged.

The union of the range-based and jump masks is used
for global FHR artifact cleaning.

These rules identify algorithmic artifact candidates,
not clinically validated artifacts.

### 17.2 Processing Order

1. Preserve the original signal arrays.
2. Calculate raw missingness and quality indicators.
3. Construct the combined raw FHR artifact mask.
4. Replace flagged FHR samples with NaN in a working copy.
5. Interpolate internal gaps containing at most 14 samples.
6. Require valid finite interpolation endpoints.
7. Preserve longer gaps and boundary gaps as NaN.
8. Recalculate processed quality masks.
9. Extract signal features from the updated dataset.

UA preprocessing remains unchanged.
AFM is preserved without interpolation.

### 17.3 Global Cleaning Results

| Indicator | Count |
|---|---:|
| Raw range-based FHR artifacts | 958 |
| Raw abrupt-jump samples | 2959 |
| Overlap between masks | 34 |
| Unique artifact samples | 3883 |
| Artifact samples interpolated | 3416 |
| Artifact samples remaining NaN | 467 |
| Originally missing samples interpolated | 135486 |
| Total FHR interpolated samples | 138902 |
| Remaining FHR NaN samples | 78356 |
| Processed FHR values below 50 bpm | 0 |
| Processed FHR values above 210 bpm | 0 |

All three signal channels retain their original dimensions
of 3701 by 1024 samples.

All 18 masks retain the same dimensions.

No eligible short internal missing intervals remain
in the processed FHR or UA channels.

The raw jump mask is not a guarantee that every processed
adjacent difference is at most 25 bpm.

### 17.4 Before and After Cleaning

| Indicator | Before | After |
|---|---:|---:|
| Processed FHR NaN | 74971 | 78356 |
| FHR interpolated samples | 138404 | 138902 |
| Interpolated range-based outliers | 515 | 0 |
| Processed range-based outliers | 1473 | 0 |
| Acceleration candidates | 2731 | 2745 |
| Deceleration candidates | 2849 | 2827 |
| UA candidates | 14156 | 14156 |

These results compare the earlier mask-based preprocessing
with the current global artifact cleaning approach.

The comparison does not establish clinical superiority.

## 18. Final Feature Set

Nine additional audit features extend the historical
81-feature set to 90 signal-derived features.

| Feature group | Count |
|---|---:|
| FHR | 54 |
| UA | 26 |
| AFM | 6 |
| FHR-UA | 4 |
| Total signal features | 90 |
| Separate doctor-derived features | 5 |

The signal CSV contains 3701 rows and 91 columns.

The doctor feature CSV contains 3701 rows and six columns.

Additional measurements include:

- Longest raw missing interval for each channel.
- Raw FHR invalid, jump and combined artifact counts.
- Event-excluded median FHR baseline.
- UA-deceleration temporal coincidence count and ratio.

The event-excluded baseline requires at least 120
remaining valid samples.

Temporal coincidence requires a UA candidate peak
within a deceleration interval and at least 80 percent
observed UA coverage.

These thresholds are exploratory methodological choices.

Following global cleaning, 49 signal features changed
and 41 remained unchanged.

All UA and AFM feature values were preserved.

## 19. Final Event Quality Results

| Indicator | Acceleration | Deceleration |
|---|---:|---:|
| Scenario A candidates | 2745 | 2827 |
| Candidates containing interpolation | 373 | 2367 |
| Interpolation affected percentage | 13.59% | 83.73% |
| Candidates with more than 20% interpolation | 155 | 1606 |
| Candidates with more than 50% interpolation | 87 | 1316 |
| Candidates overlapping raw jump flags | 36 | 620 |

Raw jump overlap refers to historical raw quality flags
at candidate positions, not untreated processed artifacts.

The high interpolation dependence of deceleration
candidates remains an important methodological limitation.

Scenario A remains the selected detector.

Scenario B excludes candidates with more than 20 percent
interpolation.

Scenario C excludes interpolated observations before
baseline estimation and event detection.

Neither alternative is clinically validated.

UA candidate detection remains unchanged, including
the broad-peak and constant-region limitations.

## 20. Final Computational and Integration Validation

The following checks passed:

- Raw artifact mask reconstruction.
- Short-gap interpolation.
- Long-gap preservation.
- Boundary-gap preservation.
- Valid interpolation endpoints.
- Interpolation mask consistency.
- Processed FHR range validation.
- UA and AFM preservation.
- Metadata and segment-order preservation.
- Feature column and sequence identifier validation.
- Infinite-value inspection.
- All 13 event visualization CSV consistency checks.
- Scenario A feature consistency.
- Official targets and folds identifier alignment.
- Source group mapping alignment.

### Group-Aware Evaluation Compatibility

| Indicator | Result |
|---|---:|
| Segments | 3701 |
| Source record groups | 1357 |
| Signal features | 90 |
| Outer folds checked | 15 |
| Inner folds checked | 45 |
| Outer source group overlap | 0 |
| Inner source group overlap | 0 |

Doctor-derived and target columns are excluded from
the signal feature dataset.

The official team fold validation report passed.

These checks establish file-level compatibility and
source-group separation. They do not establish complete
absence of every possible form of modeling leakage.

Patient-level independence cannot be verified because
persistent patient identifiers are unavailable.

Model fitting and predictive evaluation are outside
the scope of this feature extraction validation.

## 21. Dataset Reference and Attribution

Karatas and colleagues (2026), Zenodo CTG dataset.

The complete author list, dataset title, publication date,
DOI, license and project-specific modifications are
documented in [Dataset Source](dataset-source.md).

Dataset DOI: https://doi.org/10.5281/zenodo.22894097

License: Creative Commons Attribution 4.0 International.

The original dataset authors are credited for the source
dataset. The preprocessing and extracted features are
project-specific research modifications.
