# Stage 2 – Expert Score Agreement Analysis

**Work plan:** 8 December 2026  
**Status:** Analysis completed; CSV and PNG file generation confirmed on the original dataset.

## 1. Objective

This study examines score differences and agreement among three experts using 3,701 CTG segments from 1,357 source record groups. Since segments from the same source group may be dependent, the analysis was also repeated using each expert's mean score per source group.

## 2. Methods

- Friedman test and Kendall's W: overall differences in expert score ranks.
- Paired Wilcoxon signed-rank tests with Holm correction: pairwise differences (alpha = 0.05; correction applied separately at each level).
- Pearson and Spearman correlations: linear and rank-based relationships.
- Bland–Altman analysis: mean paired difference (bias) and limits of agreement (bias ± 1.96 × sample SD of differences).

## 3. Results

All 3,701 segments satisfy `doctor2 < doctor1 < doctor3`, with no exceptions.

| Analysis level | n | Friedman Q | df | p-value | Kendall's W |
|---|---:|---:|---:|---:|---:|
| Segment | 3701 | 7402 | 2 | <0.001 | 1.000 |
| Source group | 1357 | 2714 | 2 | <0.001 | 1.000 |

All three Wilcoxon comparisons were significant after Holm correction at both levels (adjusted p < 0.001; test statistic = 0 for all pairs). Kendall's W = 1 reflects consistent ordering of experts within observations, not perfect agreement between their scores. Computed p-values of zero represent numerical underflow.

### Pairwise correlations and score differences

D1, D2 and D3 denote `doctor1`, `doctor2` and `doctor3`. Differences are calculated as the first expert minus the second.

| Level | Pair | Pearson r | Spearman rho | Mean difference | Median difference |
|---|---|---:|---:|---:|---:|
| Segment | D1–D2 | 0.905 | 0.929 | 12.376 | 13.1 |
| Segment | D1–D3 | 0.851 | 0.870 | -12.182 | -12.0 |
| Segment | D2–D3 | 0.575 | 0.697 | -24.557 | -25.1 |
| Source group | D1–D2 | 0.904 | 0.901 | 11.536 | 12.6 |
| Source group | D1–D3 | 0.813 | 0.803 | -11.405 | -11.5 |
| Source group | D2–D3 | 0.511 | 0.542 | -22.941 | -24.0 |

### Bland–Altman results

| Level | Pair | Bias | SD of differences | Lower LoA | Upper LoA | Outside LoA |
|---|---|---:|---:|---:|---:|---:|
| Segment | D1–D2 | 12.376 | 2.715 | 7.054 | 17.697 | 296 (8.00%) |
| Segment | D1–D3 | -12.182 | 3.618 | -19.273 | -5.091 | 153 (4.13%) |
| Segment | D2–D3 | -24.557 | 6.057 | -36.429 | -12.686 | 213 (5.76%) |
| Source group | D1–D2 | 11.536 | 3.072 | 5.514 | 17.557 | 88 (6.48%) |
| Source group | D1–D3 | -11.405 | 3.545 | -18.354 | -4.456 | 69 (5.08%) |
| Source group | D2–D3 | -22.941 | 6.396 | -35.478 | -10.404 | 70 (5.16%) |

## 4. Interpretation and limitations

D1–D2 has the strongest correlation, whereas D2–D3 has the weakest correlation, largest absolute mean difference and widest limits of agreement at both levels. High correlation does not imply absolute agreement. The consistent ordering supports investigating systematic score offsets in the planned H4 analysis, but the original scoring protocol should be checked before attributing these offsets to individual rater bias.

Segment-level inference is exploratory due to possible dependence within source groups. Group-level analysis weights each source group equally and assumes independence between groups; it is not a full repeated-measures agreement analysis. The limits of agreement are descriptive, not confidence intervals or clinical acceptance thresholds. The generated plots still require visual inspection for trends and nonconstant variance. These results do not establish which expert is more accurate. Any predictive rater-bias correction or disagreement threshold must be estimated from training folds only.

## 5. Reproducibility and outputs

Run from the repository root with the project virtual environment active:

```bash
python src/agreement_analysis.py
```

Source: [agreement_analysis.py](../../src/agreement_analysis.py)

New result files in `results/stage-2/`:

- [expert_score_ordering.csv](../../results/stage-2/expert_score_ordering.csv)
- [friedman_results.csv](../../results/stage-2/friedman_results.csv)
- [wilcoxon_holm_results.csv](../../results/stage-2/wilcoxon_holm_results.csv)
- [correlation_results.csv](../../results/stage-2/correlation_results.csv)
- [bland_altman_results.csv](../../results/stage-2/bland_altman_results.csv)

Ten new PNG files (six Bland–Altman plots and four correlation heatmaps) are stored in [figures/stage-2/](../../figures/stage-2/). Together with the previous EDA outputs, six CSV and fourteen PNG files were confirmed by the terminal listing. The results above were checked against the successful terminal run; the individual saved files have not been independently inspected.

ICC, Krippendorff's alpha, confidence intervals and LOWESS remain part of the later Stage 2 work.