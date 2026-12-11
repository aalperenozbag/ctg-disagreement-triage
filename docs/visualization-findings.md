
# Visualization Findings

## 1. Overview

This document summarizes the exploratory visual analysis of the extracted CTG features.

The analysis includes:

- 3,701 CTG segments
- 1,024 samples per segment
- 40 extracted features
- FHR and UA signal characteristics
- Signal quality and missing-data patterns

The visualizations are exploratory and are not intended for clinical diagnosis.

## 2. FHR Visualizations

### 2.1 Distribution of Mean FHR

The mean FHR distribution is concentrated mainly around 135–140 bpm.

The segment-level mean FHR has the following descriptive statistics:

- Mean: 137.83 bpm
- Median: 137.67 bpm
- Minimum: 91.45 bpm
- Maximum: 184.84 bpm

The distribution is approximately unimodal, with relatively fewer segments at the extremes.

These values describe the mean of each complete segment and should not be interpreted directly as clinical baseline FHR values.

### 2.2 Distribution of FHR Standard Deviation

The FHR standard deviation distribution is right-skewed.

- Mean: 12.77 bpm
- Median: 11.47 bpm
- Minimum: 1.76 bpm
- Maximum: 41.96 bpm

Most segments have standard deviations concentrated approximately between 5 and 15 bpm.

A smaller number of segments exhibit substantially higher variability.

These statistics describe overall segment-level dispersion and are not equivalent to clinical beat-to-beat variability.

### 2.3 FHR Minimum vs Maximum

The minimum-versus-maximum FHR visualization shows a high concentration of observations at lower minimum FHR values.

A hexbin representation is used to make overlapping observations and point density easier to identify.

The visualization helps examine the relationship between segment-level minimum and maximum values.

### 2.4 Distribution of FHR Percentiles

The 5th and 95th percentile distributions show the spread of FHR values within individual segments.

The 5th percentile distribution contains a wider lower-value tail, while the 95th percentile distribution is concentrated at higher FHR values.

These percentiles provide information about the within-segment signal distribution.

### 2.5 Distribution of FHR Missing Ratios

Most segments have relatively low missing-data ratios.

However, a smaller group of segments has considerably higher missingness.

The original missing-data distribution is right-skewed, indicating that missing samples are not distributed equally across all segments.

This supports the importance of retaining segment-level signal-quality information during downstream analysis.

## 3. UA Visualizations

### 3.1 Distribution of Mean UA

The mean UA distribution is concentrated mainly around 20–25 dataset units.

Descriptive statistics:

- Mean: 24.06
- Median: 22.32
- Minimum: 2.06
- Maximum: 84.52

The distribution is right-skewed, with a smaller number of segments having higher mean UA values.

The dataset does not establish a physical measurement unit for these values.

### 3.2 Distribution of UA Standard Deviation

The UA standard deviation distribution is also right-skewed.

- Mean: 11.13
- Median: 8.94
- Minimum: 0
- Maximum: 42.23

Most segments have relatively low-to-moderate standard deviations, while a smaller group exhibits higher signal dispersion.

### 3.3 Distribution of UA Missing Ratios

Most segments contain relatively few missing UA samples.

One segment, index 3696, has no valid UA samples across all 1,024 observations.

Its UA statistical features are therefore NaN.

This segment is retained in the feature dataset rather than removed or artificially assigned zero values.

The completely missing segment is displayed separately to make the remaining distribution easier to examine.

### 3.4 Distribution of Maximum UA Constant-Run Duration

The maximum constant-run duration varies substantially between segments.

Most segments have relatively short constant regions, while a smaller group contains much longer constant regions.

Some segments have constant regions extending across the entire 1,024-sample window.

The previously identified 34 fully constant UA segments are potential signal-quality concerns.

Repeated values are not automatically classified as invalid measurements.

## 4. FHR and UA Feature Correlations

Spearman correlation analysis was performed using selected FHR and UA features.

Important observed correlations include:

| Feature Pair | Spearman Correlation |
|---|---:|
| FHR Std – FHR Missing Ratio | 0.75 |
| FHR Std – FHR Interpolated Ratio | 0.84 |
| FHR Missing Ratio – FHR Interpolated Ratio | 0.86 |
| UA Mean – UA Std | 0.55 |
| UA Std – UA Missing Ratio | 0.48 |
| UA Missing Ratio – UA Interpolated Ratio | 0.84 |

### Interpretation

The positive association between FHR missingness and interpolation ratio is expected because interpolation fills a subset of originally missing samples.

The same relationship applies to UA.

Therefore, correlations between missingness and interpolation ratios should not be interpreted as independent biological relationships.

The observed correlation between UA mean and UA standard deviation describes an association between segment-level signal features. It does not establish causation.

## 5. Data Quality Considerations

The exploratory analysis identified several important data-quality characteristics:

- Mean FHR missingness across segments: approximately 5.63%.
- Mean UA missingness across segments: approximately 1.87%.
- One segment contains entirely missing UA data.
- Thirty-four segments contain entirely constant UA signals.
- AFM non-missing values are constant at 60 in the released dataset.

These observations support retaining signal-quality indicators alongside the extracted features.

## 6. Methodological Limitations

- The signals are sampled at 1 Hz.
- The extracted standard deviation and consecutive-sample difference features are descriptive signal statistics.
- Beat-to-beat Short-Term Variation (STV) is not calculated because the available 1 Hz samples do not provide the beat-to-beat interval information needed for a reliable STV estimate.
- Segment-level mean FHR is not automatically equivalent to the clinical FHR baseline.
- Missing values are preserved where valid measurements are unavailable.
- AFM variability features are excluded because the non-missing AFM values are constant in the released dataset.
- The extracted features and visualizations are intended for exploratory research, not standalone clinical classification.

## 7. Reference

Ayres-de-Campos, D., Spong, C. Y., Chandraharan, E., & FIGO Intrapartum Fetal Monitoring Expert Consensus Panel. (2015). FIGO consensus guidelines on intrapartum fetal monitoring: Cardiotocography. International Journal of Gynecology & Obstetrics, 131(1), 13–24.

https://doi.org/10.1016/j.ijgo.2015.06.020
