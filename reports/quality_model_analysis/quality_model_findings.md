# Signal Quality and Model Performance Analysis

Date: 2026-12-15
Scenario: A
Target: D_SD
Status: Preliminary feasibility analysis

## 1. Objective

This analysis investigates the predictive contribution
of signal quality features and evaluates whether the
performance advantage of the full-signal model remains
consistent across different missingness levels.

## 2. Models

K1 uses 15 signal quality features:

- FHR: 6 features.
- UA: 6 features.
- AFM: 3 features.

M1 uses all 90 signal-derived features, including
the quality feature subset.

Both models use the same group-aware evaluation
partitions.

## 3. Evaluation Method

- 3,701 segments.
- 1,357 source record groups.
- Three repetitions.
- Five outer folds per repetition.
- 11,103 predictions per model.

Predictions were paired using segment identifiers,
source groups, repetitions, folds and seeds.

Absolute prediction errors were averaged across
the three repetitions for each segment.

Missingness groups were defined using the first
and second tertiles of each channel's missing ratio.

UA required unequal group sizes because 1,991
segments had no missing UA samples.

These thresholds were calculated from the complete
dataset for descriptive analysis only. They were
not used for model fitting or hyperparameter selection.

## 4. Overall Model Performance

| Model | MAE | RMSE | Spearman | AP |
|---|---:|---:|---:|---:|
| K0 | 2.3353 | 3.0354 | Undefined | 0.1993 |
| K1 | 1.4596 | 1.9032 | 0.7405 | 0.7087 |
| K2 | 2.0843 | 2.9045 | 0.3561 | 0.1997 |
| K3 | 2.1246 | 2.9244 | 0.3665 | 0.1889 |
| M1 | 0.4750 | 0.6387 | 0.9736 | 0.9487 |

These values represent averages across the
15 outer folds.

Segment-weighted MAE:

- K1: 1.458704
- M1: 0.474627
- Relative MAE reduction: approximately 67.46%.

## 5. FHR Missingness

| Group | Segments | Mean D_SD | K1 MAE | M1 MAE |
|---|---:|---:|---:|---:|
| Low | 1264 | 10.0685 | 1.7293 | 0.4856 |
| Medium | 1221 | 12.5169 | 1.4222 | 0.4584 |
| High | 1216 | 14.3811 | 1.2141 | 0.4795 |

Mean expert disagreement increased with FHR
missingness.

The quality-only model showed lower prediction
errors in the higher missingness groups.

This pattern may reflect the predictive information
contained in missingness features, differences in
target distributions, or other correlated factors.

M1 maintained relatively similar MAE values
across all three FHR missingness groups.

![FHR disagreement](fhr_disagreement.png)

![FHR model performance](fhr_model_mae.png)

## 6. UA Missingness

| Group | Segments | Mean D_SD | K1 MAE | M1 MAE |
|---|---:|---:|---:|---:|
| Low | 1991 | 12.0095 | 1.4539 | 0.4721 |
| Medium | 479 | 12.5344 | 1.4153 | 0.4588 |
| High | 1231 | 12.6582 | 1.4834 | 0.4849 |

UA missingness showed a less pronounced relationship
with expert disagreement than FHR missingness.

M1 reduced MAE by approximately 67 percent
across all three UA groups.

![UA disagreement](ua_disagreement.png)

![UA model performance](ua_model_mae.png)

## 7. AFM Missingness

| Group | Segments | Mean D_SD | K1 MAE | M1 MAE |
|---|---:|---:|---:|---:|
| Low | 1235 | 13.0072 | 1.4385 | 0.4631 |
| Medium | 1241 | 12.3394 | 1.4551 | 0.4723 |
| High | 1225 | 11.5266 | 1.4828 | 0.4887 |

AFM missingness showed an inverse descriptive
relationship with expert disagreement.

Valid AFM observations are constant at 60 in
this dataset. Therefore, the observed relationship
cannot be interpreted as an effect of fetal
movement variability.

AFM features primarily represent data availability
and recording characteristics.

Even the low AFM missingness group has substantial
missingness in absolute terms.

![AFM disagreement](afm_disagreement.png)

![AFM model performance](afm_model_mae.png)

## 8. Main Findings

- Signal quality features contain substantial
  predictive information about expert disagreement.
- M1 achieved lower mean absolute error than K1
  in all nine channel-specific missingness groups.
- FHR missingness showed the strongest descriptive
  gradient in expert disagreement among the channels.
- UA missingness showed a weaker gradient.
- AFM missingness showed an inverse gradient.
- M1 maintained relatively similar errors across
  the investigated missingness groups.

## 9. Limitations

- Results originate from the preliminary Stage 6
  feasibility run with full_grid set to false.
- Missingness strata are exploratory.
- Associations do not establish causality.
- Segments within source record groups may be dependent.
- Repeated predictions are not independent observations.
- The nine groups overlap across channels.
- No subgroup confidence intervals were calculated.
- Paired source-group bootstrap results remain pending.
- High predictive performance warrants additional
  feature provenance and leakage checks.
- No external clinical validation was performed.
- These findings do not establish clinical utility.
- This analysis does not replace the formal H3
  evaluation planned for a later round.

## 10. Generated Outputs

- segment_level_errors.csv
- quality_group_summary.csv
- missingness_thresholds.csv
- Six missingness and model performance figures.

No additional model training was performed.
