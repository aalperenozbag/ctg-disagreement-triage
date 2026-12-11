# Statistical Analysis Findings

## 1. Overview

Statistical analyses were conducted to investigate the relationship between signal missingness and inter-observer disagreement in the Fırat CTG dataset.

The analysis included three signal channels:

- FHR (Fetal Heart Rate)
- UA (Uterine Activity)
- AFM (Fetal Movement)

Two disagreement measures were evaluated:

- **D_SD:** Standard deviation of the three doctors' assessments, calculated using sample standard deviation (`ddof=1`).
- **D_B:** Mean absolute difference between doctor 1 and doctors 2 and 3.

The D_B definition follows the project's existing quality-analysis implementation.

## 2. Spearman Correlation Analysis

Spearman rank correlation was used to assess monotonic associations between signal-quality indicators and disagreement measures.

Previously obtained results showed:

| Channel | Disagreement measure | Spearman ρ |
|---|---|---:|
| FHR | D_SD | 0.654 |
| FHR | D_B | 0.654 |
| UA | D_SD | 0.101 |
| UA | D_B | 0.101 |
| AFM | D_SD | -0.217 |
| AFM | D_B | -0.216 |

FHR missingness showed a relatively strong positive association with both disagreement measures. UA missingness showed a weak positive association. AFM correlations require caution because the channel has a very high missing-data ratio and all observed values are constant at 60.

These correlations describe associations and do not establish causation.

## 3. Kruskal–Wallis Analysis

Kruskal–Wallis tests were conducted to compare disagreement distributions across groups defined by channel-specific missingness ratios.

Missingness groups were created using tertiles where the data distribution allowed three distinct groups. Duplicate quantile boundaries were dropped rather than forcing artificial group boundaries.

For UA, only two distinct groups could be formed. Six completely missing AFM segments were excluded from the AFM comparison.

### 3.1 Group sizes

| Channel | Low | Medium | High | Excluded |
|---|---:|---:|---:|---:|
| FHR | 1,264 | 1,221 | 1,216 | 0 |
| UA | 2,470 | — | 1,231 | 0 |
| AFM | 1,235 | 1,241 | 1,219 | 6 |

### 3.2 Test results

| Channel | Measure | H statistic | Raw p-value | BH-adjusted p-value | Epsilon-squared |
|---|---|---:|---:|---:|---:|
| FHR | D_SD | 1275.7861 | 9.26 × 10⁻²⁷⁸ | 2.78 × 10⁻²⁷⁷ | 0.3445 |
| FHR | D_B | 1278.0087 | 3.05 × 10⁻²⁷⁸ | 1.83 × 10⁻²⁷⁷ | 0.3451 |
| UA | D_SD | 22.8335 | 1.77 × 10⁻⁶ | 1.77 × 10⁻⁶ | 0.0059 |
| UA | D_B | 22.9855 | 1.63 × 10⁻⁶ | 1.77 × 10⁻⁶ | 0.0059 |
| AFM | D_SD | 154.2143 | 3.26 × 10⁻³⁴ | 5.65 × 10⁻³⁴ | 0.0412 |
| AFM | D_B | 153.9247 | 3.76 × 10⁻³⁴ | 5.65 × 10⁻³⁴ | 0.0412 |

Benjamini–Hochberg correction was applied across the six Kruskal–Wallis tests. All six tests were statistically significant at the 0.05 level after correction.

### 3.3 Interpretation

FHR showed the largest effect sizes (ε² approximately 0.345), indicating substantial differences in disagreement distributions across missingness groups.

UA showed statistically significant results but very small effect sizes (ε² approximately 0.006). Therefore, statistical significance should not be interpreted as a strong practical effect.

AFM showed smaller effect sizes than FHR (ε² approximately 0.041). Its results must be interpreted cautiously because of the channel's high missingness and constant observed values.

The Kruskal–Wallis test identifies whether at least one group differs from another; it does not identify the specific pairs responsible for the difference.

## 4. Dunn Post-hoc Analysis

Dunn pairwise comparisons were performed for channels with three available missingness groups. Holm correction was applied to the pairwise p-values within each channel and disagreement measure.

UA was not subjected to a three-group post-hoc analysis because only two groups were available.

### 4.1 FHR results

All three pairwise comparisons were statistically significant after Holm correction for both disagreement measures.

| Measure | Comparison | Z statistic | Holm-adjusted p-value |
|---|---|---:|---:|
| D_SD | Low vs Medium | -17.5658 | 4.51 × 10⁻⁶⁹ |
| D_SD | Low vs High | -35.7181 | 6.20 × 10⁻²⁷⁹ |
| D_SD | Medium vs High | -18.0158 | 2.93 × 10⁻⁷² |
| D_B | Low vs Medium | -17.5887 | 3.01 × 10⁻⁶⁹ |
| D_B | Low vs High | -35.7492 | 2.04 × 10⁻²⁷⁹ |
| D_B | Medium vs High | -18.0240 | 2.53 × 10⁻⁷² |

The negative rank differences indicate that the lower-missingness groups had lower disagreement ranks than the groups they were compared with.

For both D_SD and D_B, the observed ordering was:

**Low < Medium < High**

This indicates progressively higher disagreement ranks across increasing FHR missingness groups.

### 4.2 AFM results

All three pairwise comparisons were statistically significant after Holm correction for both disagreement measures.

| Measure | Comparison | Z statistic | Holm-adjusted p-value |
|---|---|---:|---:|
| D_SD | Low vs Medium | 5.8722 | 4.30 × 10⁻⁹ |
| D_SD | Low vs High | 12.4128 | 6.68 × 10⁻³⁵ |
| D_SD | Medium vs High | 6.5747 | 9.75 × 10⁻¹¹ |
| D_B | Low vs Medium | 5.8584 | 4.67 × 10⁻⁹ |
| D_B | Low vs High | 12.4008 | 7.76 × 10⁻³⁵ |
| D_B | Medium vs High | 6.5765 | 9.63 × 10⁻¹¹ |

The positive rank differences indicate higher disagreement ranks in the lower-missingness groups compared with the higher-missingness groups.

This direction should not be interpreted as evidence that AFM missingness reduces disagreement. The AFM channel has substantial missingness, and all observed values are constant at 60. These properties limit the biological interpretation of the results.

## 5. Overall Findings

The strongest and most consistent statistical pattern was observed in FHR:

- FHR missingness had a relatively strong positive Spearman association with both disagreement measures.
- Kruskal–Wallis tests identified differences across all three FHR missingness groups.
- Dunn post-hoc tests found significant differences between every pair of FHR groups.
- The ordering of disagreement ranks increased from Low to Medium to High missingness.

UA results were statistically significant, but effect sizes were very small. AFM results require particular caution because of the channel's high missingness and constant observed values.

These analyses identify associations and differences between groups. They do not establish that missingness causes inter-observer disagreement.

## 6. Output Files

The analysis scripts generate the following result files:

- `results/signal_strata_summary.csv`
- `results/signal_strata_tests.csv`
- `results/dunn_posthoc_results.csv`

The analyses can be reproduced using:

- `src/kruskal_wallis_analysis.py`
- `src/dunn_posthoc_analysis.py`
