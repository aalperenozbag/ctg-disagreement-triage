# Methodology and Limitations

## 1. Dataset Description

This project uses the Fırat CTG dataset.

The dataset contains:

- 3,701 CTG segments.
- 1,024 samples per segment.
- 1,357 source record groups.
- Three signal channels: FHR, UA, and AFM.
- Three individual doctor assessments and corresponding disagreement-related information.

The signals are sampled at 1 Hz, meaning that each sample represents one second.

The dataset is used for exploratory signal processing, data-quality assessment, and feature extraction.

## 2. Dataset Loading and Validation

The original dataset was loaded and inspected using Python, NumPy, and Pandas.

Signal arrays were converted into numerical representations, with unavailable observations represented as NaN.

The following properties were checked:

- Number of segments.
- Signal dimensions.
- Missing observations.
- Signal value ranges.
- Metadata structure.
- Original dataset split information.

The processed dataset was serialized using Python pickle format for subsequent analysis.

## 3. Signal Quality Analysis

Signal quality was examined separately for FHR, UA, and AFM.

The analysis included:

- Missing sample ratios.
- Zero and invalid-value inspection.
- Longest consecutive unavailable intervals.
- Segment-level signal quality.
- Constant-region analysis.
- Relationships between signal quality and doctor disagreement measures.

Missingness was evaluated before interpolation to preserve information about the original signal quality.

The analysis identified substantial missingness in AFM. All non-missing AFM observations in the released dataset had the same value (60).

Therefore, AFM variability features were excluded from the current feature extraction process.

## 4. Preprocessing

### 4.1 Missing-Value Handling

Short internal missing intervals were interpolated using linear interpolation.

Only internal missing intervals containing up to 14 consecutive samples were filled.

Longer missing intervals were preserved as NaN.

Leading and trailing missing intervals were not extrapolated.

The preprocessing process produced the following results:

| Signal | Original Missing Samples | Remaining Missing Samples | Interpolated Samples |
|---|---:|---:|---:|
| FHR | 213,375 | 74,971 | 138,404 |
| UA | 70,889 | 46,802 | 24,087 |
| AFM | 3,169,035 | 3,169,035 | 0 |

### 4.2 FHR Quality Masks

Several masks were retained to preserve information about the original and processed FHR signals:

- `fhr_raw_outliers`
- `fhr_interpolated`
- `fhr_interpolated_outliers`
- `fhr_processed_outliers`

These masks allow the analysis to distinguish original suspicious observations from values introduced through interpolation.

Values above 210 bpm were treated as suspicious candidates rather than automatically removed.

Interpolation can also create additional values above this threshold. Therefore, original and interpolation-related observations were tracked separately.

### 4.3 UA Signal Handling

UA short internal missing intervals were interpolated using the same short-gap interpolation policy.

Constant regions were analyzed separately using the original UA signal.

Repeated values were not automatically removed because constant regions do not necessarily indicate invalid measurements.

No signal values were removed solely because they belonged to a constant region.

## 5. Feature Extraction

A total of 40 segment-level features were extracted:

- 24 FHR features.
- 16 UA features.

FHR features include descriptive statistics, percentiles, consecutive-sample differences, selected threshold-based proportions, and signal-quality ratios.

UA features include descriptive statistics, percentiles, consecutive-sample differences, constant-region durations, and signal-quality ratios.

Features were calculated for each of the 3,701 segments.

The resulting feature table contains:

- 3,701 rows.
- 40 extracted features.
- 1 segment identifier column.
- 41 columns in total.

The resulting dataset was saved as:

`data/processed/features.csv`

Missing feature values were preserved when a valid measurement could not be calculated.

For example, segment index 3696 contains no valid UA observations. Its UA statistical features are therefore NaN.

## 6. Constant-Region Analysis

UA constant regions were identified by detecting consecutive samples with identical values.

Missing samples were treated as boundaries between constant regions.

The analysis identified:

- 1,306,554 total constant regions.
- 47,044 regions lasting at least 10 seconds.
- 8,191 regions lasting at least 30 seconds.
- 2,688 regions lasting at least 60 seconds.
- 34 segments with entirely constant UA signals.

These 34 segments represent approximately 0.92% of all segments.

The results were documented as potential signal-quality concerns. The corresponding signal values were not removed or modified.

## 7. Statistical Analysis and Visualization

Exploratory visualizations were created to examine:

- FHR mean distribution.
- FHR standard deviation distribution.
- FHR minimum and maximum values.
- FHR percentile distributions.
- FHR missingness.
- UA mean distribution.
- UA standard deviation distribution.
- UA missingness.
- Maximum UA constant-region duration.
- Spearman correlations between selected FHR and UA features.

Spearman correlation was used to examine monotonic relationships between selected segment-level features.

Correlation results were treated as descriptive associations rather than evidence of causation.

Missingness and interpolation ratios are mathematically related because interpolation fills a subset of originally missing observations. Their correlation must therefore be interpreted with this dependency in mind.

## 8. Methodological Limitations

### 8.1 Sampling Frequency

The dataset contains signals sampled at 1 Hz.

This sampling resolution does not provide the beat-to-beat interval information required for a reliable Short-Term Variation (STV) calculation.

Consequently, STV was not calculated.

The extracted FHR standard deviation and consecutive-sample difference features are descriptive statistics and must not be presented as equivalent to clinical beat-to-beat variability.

### 8.2 Missing Data

Missing observations may affect statistical features and visualizations.

Interpolation is limited to short internal gaps. Longer gaps remain unavailable.

Interpolation does not restore the original physiological measurements and may influence derived signal statistics.

### 8.3 AFM Signal Limitation

The non-missing AFM values in the released dataset are constant at 60.

Therefore, meaningful AFM variability features cannot be obtained from the currently available representation.

The original underlying device measurements would need to be investigated before drawing conclusions about the physiological meaning of this channel.

### 8.4 UA Measurement Units

The physical measurement unit of UA values has not been established from the available dataset information.

UA features are therefore reported in dataset units rather than an assumed physical unit.

### 8.5 Segment-Level Analysis

The extracted features describe individual signal segments.

They should not automatically be interpreted as independent patient-level observations or as clinical diagnoses.

### 8.6 Clinical Interpretation

This work focuses on exploratory data analysis, signal processing, and feature extraction.

The extracted features are not independently sufficient for clinical classification or diagnosis.

Clinical interpretation requires appropriate clinical context, validated methods, and expert assessment.

## 9. Reference

Ayres-de-Campos, D., Spong, C. Y., Chandraharan, E., & FIGO Intrapartum Fetal Monitoring Expert Consensus Panel. (2015). FIGO consensus guidelines on intrapartum fetal monitoring: Cardiotocography. *International Journal of Gynecology & Obstetrics, 131*(1), 13–24.

https://doi.org/10.1016/j.ijgo.2015.06.020

The FIGO guideline describes FHR variability using average bandwidth amplitude evaluated in one-minute segments. This project does not claim to reproduce that clinical assessment from the available 1 Hz samples.