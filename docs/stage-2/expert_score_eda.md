# Stage 2 – Exploratory Data Analysis of Expert Scores

**Prepared by:** Amine Açar  
**Date:** December 6, 2026  
**Project:** CTG Disagreement Triage

## 1. Objective

The objective of this analysis is to examine the distribution of the three expert scores, validate the score data, and identify preliminary differences in expert scoring patterns.

## 2. Dataset Overview

- Total segments: 3,701
- Unique source recording groups: 1,357
- Number of original columns: 11
- Number of experts: 3
- Samples per signal channel: 1,024

The analysis focuses on doctor1, doctor2, doctor3, and doctoravg, together with segment and source group identifiers.

## 3. Data Quality Validation

| Quality check | Result |
|---|---:|
| Missing values in selected columns | 0 |
| Duplicate sequence IDs | 0 |
| Infinite score values | 0 |
| Rows checked for average validation | 3,701 |
| Matching average scores | 3,701 |
| Mismatching average scores | 0 |
| Excluded rows | 0 |

The provided doctoravg values were consistent with the arithmetic mean of the three expert scores. The maximum absolute difference was approximately 7.11 × 10⁻¹⁵, which is negligible and consistent with floating-point precision.

No imputation or record removal was required for this descriptive score analysis.

## 4. Descriptive Statistics

| Expert | Count | Mean | SD | Median | Min | Max | IQR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Doctor 1 | 3701 | 74.008 | 5.231 | 74.300 | 43.2 | 92.8 | 6.0 |
| Doctor 2 | 3701 | 61.632 | 6.282 | 61.000 | 27.7 | 87.7 | 5.3 |
| Doctor 3 | 3701 | 86.190 | 6.813 | 86.500 | 54.1 | 100.0 | 9.5 |
| Doctor Average | 3701 | 73.943 | 5.603 | 74.167 | 41.667 | 92.767 | 6.933 |

Sample standard deviation was calculated using ddof=1.

## 5. Preliminary Findings

Doctor 2 has the lowest mean score, while Doctor 3 has the highest mean score. Doctor 1 has an intermediate scoring level.

The observed mean differences are:

- Doctor 1 – Doctor 2: 12.376
- Doctor 3 – Doctor 1: 12.182
- Doctor 3 – Doctor 2: 24.557

Doctor 1 has the lowest standard deviation, whereas Doctor 3 has the highest standard deviation and interquartile range.

These descriptive findings suggest possible systematic differences in expert scoring patterns. However, statistical significance and inter-rater agreement have not yet been evaluated.

## 6. Score Distributions

Individual and comparative histograms were generated using common five-point bins.

The main concentrations of scores were approximately:

- Doctor 1: 70–80
- Doctor 2: 55–65
- Doctor 3: 80–95

The distributions show distinct scoring levels among the three experts.

![Comparison of expert score distributions](../../figures/stage-2/doctor_scores_comparison.png)

## 7. Source Group Overlap

The existing dataset validation script identified the following source group overlaps in the original benchmark splits:

| Split comparison | Shared source groups |
|---|---:|
| Train / Validation | 169 |
| Train / Test | 201 |
| Validation / Test | 122 |
| Unique groups spanning multiple splits | 278 |

Approximately 20.49% of the 1,357 source recording groups appear in multiple benchmark splits.

This indicates a potential data leakage risk and supports the use of group-aware data splitting for subsequent model evaluation.

## 8. Generated Outputs

**Source code:**

- src/eda_scores.py

**Results:**

- results/stage-2/descriptive_statistics.csv

**Figures:**

- figures/stage-2/doctor1_histogram.png
- figures/stage-2/doctor2_histogram.png
- figures/stage-2/doctor3_histogram.png
- figures/stage-2/doctor_scores_comparison.png

## 9. Limitations and Next Steps

The current analysis is descriptive and does not establish which expert is more accurate.

Multiple segments may originate from the same source recording group. Therefore, within-group dependence must be considered in subsequent statistical inference.

The next analyses include:

- Friedman test
- Pairwise Wilcoxon signed-rank tests
- Holm correction
- Pearson and Spearman correlations
- Bland–Altman analysis
- Intraclass correlation coefficients
- Krippendorff's alpha

Possible systematic expert scoring differences will also be investigated in the subsequent H4 analysis.

## 10. Reproducibility

Run the following command from the project root:

`python src/eda_scores.py`

The script generates descriptive statistics and expert score histograms from the original workbook.