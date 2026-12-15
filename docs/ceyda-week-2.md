# WEEK 2 PROGRESS REPORT
## Signal Quality Assessment and Expert Disagreement Analysis

### 1. Objective

The main objective of the second week was to investigate the quality and availability of the FHR, UA, and AFM signal channels and examine whether signal quality is associated with disagreement among the three expert ratings.

The analysis focused on calculating missing-data measurements, identifying long signal gaps, and evaluating the relationship between signal quality and expert disagreement.

### 2. Signal Quality Metrics

A Python analysis script named `quality_analysis.py` was developed to calculate signal quality measurements for each segment and channel.

The following metrics were considered:

**2.1. Missing Ratio**

The proportion of missing samples within a signal segment.

\[
Missing\ Ratio = \frac{N_{missing}}{N_{total}}
\]

**2.2. Zero Ratio**

The proportion of samples whose remaining stored value is equal to zero.

**2.3. Invalid Ratio**

The proportion of samples whose remaining stored value is equal to 255.

**2.4. Longest Missing Duration**

The longest consecutive sequence of unavailable samples within a segment.

Since the dataset has an effective temporal resolution of 1 Hz, the number of consecutive unavailable samples corresponds to the duration in seconds.

For this calculation, missing values, zero values, and values equal to 255 were considered unavailable.

### 3. Signal Quality Results

The mean missing ratios were calculated across all 3,701 segments.

| Signal channel | Mean missing ratio | Mean missing percentage |
|---|---:|---:|
| FHR | 0.056302 | 5.63% |
| UA | 0.018705 | 1.87% |
| AFM | 0.836196 | 83.62% |

The results indicate substantial differences in signal availability between the three channels.

AFM has the highest missing-data proportion, with approximately 83.62% missing samples on average.

FHR has an average missing proportion of approximately 5.63%, while UA has the lowest missing proportion at approximately 1.87%.

The longest missing-duration measurements also revealed important differences:

| Signal channel | Mean longest unavailable run | Maximum |
|---|---:|---:|
| FHR | 16.72 seconds | 59 seconds |
| UA | 8.99 seconds | 1,024 seconds |
| AFM | 217.06 seconds | 1,024 seconds |

These findings show that some AFM and UA segments contain very long periods of unavailable signal data.

### 4. Expert Disagreement Targets

Two disagreement measurements were calculated from the three expert ratings.

**4.1. D_SD**

D_SD represents the sample standard deviation of the three expert ratings.

\[
D_{SD}=SD(doctor1,doctor2,doctor3)
\]

A higher value indicates greater variation among the expert ratings.

**4.2. D_B**

D_B measures the average absolute deviation of the second and third expert ratings from the first expert's rating.

\[
D_B =
\frac{
|doctor1-doctor2|+
|doctor1-doctor3|
}{2}
\]

These measurements were used as disagreement targets in the signal quality analyses.

### 5. Spearman Correlation Analysis

Spearman rank correlation was used to examine the relationship between signal quality measurements and expert disagreement.

The analysis was performed separately for D_SD and D_B.

#### 5.1. Missing Ratio and Expert Disagreement

| Signal channel | D_SD: Spearman ρ | D_B: Spearman ρ |
|---|---:|---:|
| FHR | 0.653723 | 0.654082 |
| UA | 0.100960 | 0.101099 |
| AFM | -0.216713 | -0.216445 |

The results indicate different relationships for the three signal channels.

**FHR:** A strong positive association was observed between missing-data ratio and expert disagreement. Segments with higher FHR missingness tended to have higher disagreement values.

**UA:** A weak positive association was observed. The relationship was statistically significant but considerably weaker than the FHR association.

**AFM:** A negative association was observed. Segments with higher AFM missingness tended to have lower disagreement values in this dataset. This unexpected result requires further investigation.

#### 5.2. Longest Missing Duration and Expert Disagreement

| Signal channel | D_SD: Spearman ρ | D_B: Spearman ρ |
|---|---:|---:|
| FHR | 0.441132 | 0.441554 |
| UA | 0.099072 | 0.099186 |
| AFM | -0.000133 | -0.000040 |

The longest unavailable duration showed a moderate positive association with disagreement for FHR, a weak positive association for UA, and almost no association for AFM.

The results suggest that the proportion of missing AFM samples and the duration of its longest missing interval represent different aspects of signal availability.

#### 5.3. Zero and Invalid Ratios

The remaining zero and invalid ratios were constant at zero across the released dataset.

Consequently, Spearman correlation could not be calculated for these variables because they had no variation.

An important preprocessing limitation must be considered: according to the dataset documentation, original values of 0 and 255 were already converted to missing values during preprocessing. Therefore, the original raw zero and 255 proportions cannot be recovered from the released Excel file.

### 6. Missingness-Stratified Analysis

To investigate the observed correlations further, segments were divided into three groups according to their channel-specific missing ratios.

- Low missingness
- Medium missingness
- High missingness

The groups were defined separately for each channel using the 33rd and 67th percentiles (tertiles) of that channel's missing-ratio distribution. Therefore, the thresholds differ between FHR, UA, and AFM. The resulting approximate boundaries were:

| Signal channel | Low missingness | Medium missingness | High missingness |
|---|---|---|---|
| FHR | ≤ 2.25% | > 2.25% to 5.96% | > 5.96% |
| UA | ≤ 0% | > 0% to 0.98% | > 0.98% |
| AFM | ≤ 80.76% | > 80.76% to 90.04% | > 90.04% |

These are relative, channel-specific groups. In particular, the AFM low-missingness group still has a high absolute missing-data proportion; it should not be interpreted as high-quality or nearly complete signal data.

The number of segments in each group was:

| Signal channel | Low (n) | Medium (n) | High (n) |
|---|---:|---:|---:|
| FHR | 1,264 | 1,221 | 1,216 |
| UA | 1,991 | 479 | 1,231 |
| AFM | 1,235 | 1,241 | 1,225 |

The group comparisons were performed separately for FHR, UA, and AFM.

The median disagreement values were compared across these groups.

#### 6.1. FHR Results

| Missingness group | D_SD median | D_B median |
|---|---:|---:|
| Low | 10.500 | 10.475 |
| Medium | 12.551 | 12.550 |
| High | 14.550 | 14.550 |

A clear increasing trend was observed. The high-missingness group had the highest median disagreement.

The Kruskal-Wallis test showed a statistically significant difference between groups:

- D_SD: H = 1275.786, p = 9.25927 × 10⁻²⁷⁸
- D_B: H = 1278.009, p = 3.04748 × 10⁻²⁷⁸

These results support the observed positive association between FHR missingness and expert disagreement.

#### 6.2. UA Results

| Missingness group | D_SD median | D_B median |
|---|---:|---:|
| Low | 12.353 | 12.350 |
| Medium | 12.660 | 12.650 |
| High | 12.811 | 12.800 |

A small increase in disagreement was observed as UA missingness increased.

The Kruskal-Wallis results were:

- D_SD: H = 30.883, p = 1.96749 × 10⁻⁷
- D_B: H = 30.957, p = 1.89587 × 10⁻⁷

Although statistically significant, the differences in median disagreement were relatively small.

#### 6.3. AFM Results

| Missingness group | D_SD median | D_B median |
|---|---:|---:|
| Low | 13.250 | 13.250 |
| Medium | 12.507 | 12.500 |
| High | 12.050 | 12.050 |

Unlike FHR and UA, AFM showed a decreasing trend in disagreement as missingness increased.

The Kruskal-Wallis results were:

- D_SD: H = 156.019, p = 1.32089 × 10⁻³⁴
- D_B: H = 155.716, p = 1.53673 × 10⁻³⁴

This result is statistically significant, but its direction differs from the other channels.

### 7. AFM Sensitivity Analysis

An additional analysis was conducted to investigate whether the negative AFM association was caused by segments in which the entire AFM channel was missing.

Segments with an AFM missing ratio equal to 1.0 were excluded.

The dataset decreased from 3,701 to 3,695 segments.

The negative trend remained:

| Missingness group | D_SD median |
|---|---:|
| Low | 13.250 |
| Medium | 12.507 |
| High | 12.052 |

The Kruskal-Wallis result for D_SD was:

- H = 154.214
- p = 3.25682 × 10⁻³⁴

This indicates that the observed negative relationship was not explained solely by completely missing AFM segments.

However, the underlying reason for this channel-specific pattern has not yet been established.

### 8. Visualization

A grouped bar chart was generated using Matplotlib.

The figure compares median D_SD values across low, medium, and high missingness groups for FHR, UA, and AFM. The updated version is intended to display the segment count (n) above each bar and the channel-specific missingness boundaries in the figure annotation.

The visualization highlights three different patterns:

- FHR: increasing disagreement with higher missingness.
- UA: a relatively small increase in disagreement.
- AFM: decreasing disagreement with higher missingness.

The figure was saved as:

`figures/signal_disagreement_by_missingness.png`

### 9. Technical Implementation and Outputs

The following scripts and result files were created or used during the second week:

**Python scripts**
- `src/quality_analysis.py`
- `src/signal_strata_analysis.py`
- `src/plot_signal_strata.py`

**Result files**
- `results/signal_quality.csv`
- `results/spearman_results.csv`
- `results/signal_strata_summary.csv`
- `results/signal_strata_tests.csv`
- `figures/signal_disagreement_by_missingness.png`

The analysis was performed using Python, Pandas, NumPy, SciPy, and Matplotlib.

### 10. Limitations and Interpretation

Several limitations must be considered when interpreting the results.

First, the original raw zero and 255 values were already converted to missing values during the dataset preprocessing stage. Therefore, the calculated zero and invalid ratios do not represent the original raw-data proportions.

Second, the dataset does not provide persistent patient identifiers. Therefore, the statistical findings should be interpreted at the segment level rather than as independent patient-level evidence.

Third, statistical associations do not establish causal relationships.

Finally, D_SD and D_B are calculated from overlapping expert ratings and are structurally related. Their similar results should not be treated as two fully independent confirmations.

### 11. Week 2 Conclusion

The second week successfully established a signal quality assessment process and investigated the relationship between signal availability and expert disagreement.

FHR missingness showed the strongest positive association with disagreement. UA demonstrated a weaker positive relationship, while AFM showed an unexpected negative relationship that remained after excluding completely missing segments.

These findings provide an initial basis for the H3 analysis and identify channel-specific signal quality patterns that should be considered during the next stage of feature extraction and signal inspection.

The next stage will focus on examining individual CTG segments visually, investigating signal artifacts and short gaps, and extracting signal-level features for subsequent modeling.