# Full-Grid Signal Quality and Model Performance Analysis

## 1. Objective

This analysis updates the previous Stage 6 pilot quality
assessment using the full-grid Scenario A feasibility results.

The objective is to investigate whether the performance
advantage of M1 over the quality-only K1 baseline is preserved
across different levels of FHR, UA, and AFM missingness.

The analysis also evaluates whether full-grid hyperparameter
optimization improves model performance consistently across
the previously defined missingness groups.

## 2. Experimental Consistency and Validation

The pilot and full-grid experiments use the same:

- Original CTG dataset
- Signal-derived feature set
- Target definitions
- Group-aware cross-validation folds
- Experiment configuration
- Feature commit: 7b96e7fe94c06cf7bae9b2e60512912094ca37d5

The full-grid experiment manifest confirms full_grid=true.

Input checksum validation passed for the workbook, folds,
targets, features, and configuration. Fold and target files
were validated with line-ending equivalence.

Both prediction files contain 55,515 rows across five models.
Each model provides 11,103 out-of-fold predictions covering
3,701 segments, 1,357 source record groups, and three repeats.

Prediction alignment, target consistency, and high-disagreement
label consistency were verified between the experiments.

Only K1 and M1 predictions changed beyond the numerical
comparison tolerance. K0, K2, and K3 remained unchanged.

No additional model training was performed in this analysis.

## 3. Analysis Methodology

K1 represents the quality-only baseline, while M1 uses the
full signal-derived feature set.

Absolute prediction errors were calculated separately for
each out-of-fold prediction. Errors were then averaged across
the three repeats for each segment.

Segments were classified into Low, Medium, and High
missingness groups using the empirical one-third and
two-thirds quantiles of each channel.

These thresholds were calculated for descriptive analysis
only and were not used for model training or selection.

The missingness thresholds and group compositions were
identical between the pilot and full-grid analyses.

| Channel | Lower threshold | Upper threshold |
|---------|----------------:|----------------:|
| FHR | 0.022461 | 0.059570 |
| UA | 0.000000 | 0.009766 |
| AFM | 0.807617 | 0.900391 |

The Low group includes values at or below the lower threshold.
The Medium group includes values above the lower threshold
and at or below the upper threshold.
The High group includes values above the upper threshold.

## 4. Overall Model Performance

### 4.1 Equal-fold mean metrics

| Model | Experiment | MAE | RMSE | Spearman | AP |
|-------|------------|----:|-----:|---------:|---:|
| K1 | Pilot | 1.459627 | 1.903231 | 0.740487 | 0.708697 |
| K1 | Full-grid | 1.458632 | 1.901299 | 0.741117 | 0.711217 |
| M1 | Pilot | 0.474958 | 0.638672 | 0.973590 | 0.948715 |
| M1 | Full-grid | 0.459768 | 0.636769 | 0.974303 | 0.951181 |

Full-grid optimization improved the reported mean metrics
for both K1 and M1.

### 4.2 Segment-weighted performance

| Model | Pilot MAE | Full-grid MAE |
|-------|----------:|--------------:|
| K1 | 1.458704 | 1.457698 |
| M1 | 0.474627 | 0.459156 |

M1 achieved approximately 68.50% lower segment-weighted MAE
than K1 in the full-grid experiment.

Segment-weighted MAE and equal-fold mean MAE use different
aggregation methods and should not be treated as identical.

## 5. FHR Missingness Analysis

| Group | Segments | Mean D_SD | K1 MAE | M1 MAE | MAE reduction |
|-------|---------:|----------:|-------:|-------:|--------------:|
| Low | 1264 | 10.0685 | 1.7291 | 0.4610 | 73.34% |
| Medium | 1221 | 12.5169 | 1.4191 | 0.4463 | 68.55% |
| High | 1216 | 14.3811 | 1.2144 | 0.4701 | 61.29% |

Mean expert disagreement increased across FHR missingness
groups. The High group exhibited approximately 42.83% higher
mean disagreement than the Low group.

Despite this increase, M1 maintained relatively consistent
prediction errors across the three groups.

The relative advantage of M1 over K1 decreased as FHR
missingness increased, but remained substantial in every
group.

The decreasing K1 error across FHR missingness groups should
not be interpreted as evidence that missing data improves
signal quality or prediction performance causally.

![FHR disagreement](fhr_disagreement.png)

![FHR model performance](fhr_model_mae.png)

## 6. UA Missingness Analysis

| Group | Segments | Mean D_SD | K1 MAE | M1 MAE | MAE reduction |
|-------|---------:|----------:|-------:|-------:|--------------:|
| Low | 1991 | 12.0095 | 1.4531 | 0.4517 | 68.91% |
| Medium | 479 | 12.5344 | 1.4174 | 0.4489 | 68.33% |
| High | 1231 | 12.6582 | 1.4809 | 0.4752 | 67.91% |

UA missingness showed a smaller descriptive gradient in
expert disagreement than FHR missingness.

M1 maintained a consistent relative advantage over K1
across all UA missingness groups.

The unequal group sizes result from the concentration of
segments with zero UA missingness. Consequently, empirical
quantile thresholds do not produce equally sized groups.

![UA disagreement](ua_disagreement.png)

![UA model performance](ua_model_mae.png)

## 7. AFM Missingness Analysis

| Group | Segments | Mean D_SD | K1 MAE | M1 MAE | MAE reduction |
|-------|---------:|----------:|-------:|-------:|--------------:|
| Low | 1235 | 13.0072 | 1.4365 | 0.4408 | 69.32% |
| Medium | 1241 | 12.3394 | 1.4529 | 0.4583 | 68.46% |
| High | 1225 | 11.5266 | 1.4839 | 0.4786 | 67.75% |

Unlike FHR, AFM missingness exhibited an inverse descriptive
relationship with expert disagreement.

Both models showed increasing MAE across AFM missingness
groups, while M1 consistently maintained lower errors.

The AFM channel contains constant observed values and
substantial missingness. Its results should therefore be
interpreted in terms of data availability and quality,
rather than physiological movement variability.

Even the Low AFM missingness group has substantial missing
data, with a mean missingness ratio of approximately 70.92%.

![AFM disagreement](afm_disagreement.png)

![AFM model performance](afm_model_mae.png)

## 8. Pilot versus Full-Grid Comparison

Positive improvement percentages indicate a reduction in
MAE relative to the pilot experiment.

| Channel | Group | K1 improvement | M1 improvement |
|---------|-------|---------------:|---------------:|
| FHR | Low | 0.0108% | 5.0627% |
| FHR | Medium | 0.2211% | 2.6189% |
| FHR | High | -0.0238% | 1.9764% |
| UA | Low | 0.0568% | 4.3181% |
| UA | Medium | -0.1498% | 2.1627% |
| UA | High | 0.1695% | 1.9966% |
| AFM | Low | 0.1349% | 4.8169% |
| AFM | Medium | 0.1502% | 2.9615% |
| AFM | High | -0.0762% | 2.0636% |

The main findings are:

- M1 improved in all nine missingness groups.
- K1 improved in six of nine groups.
- M1 achieved lower MAE than K1 in all nine groups.
- The largest M1 improvement occurred in the FHR Low group.
- For each channel, the largest M1 improvement occurred
  in its Low missingness group.
- The relative MAE advantage of M1 over K1 increased
  in every missingness group.

![M1 pilot versus full-grid](pilot_vs_full_grid_m1_mae.png)

![Relative MAE improvement](full_grid_mae_improvement.png)

## 9. Scientific Interpretation

The full-grid results preserve the main findings of the
previous pilot quality analysis.

The quality-only baseline demonstrates that signal quality
and missingness contain predictive information about expert
disagreement.

However, the consistently lower errors of M1 suggest that
the full signal-derived feature set provides additional
predictive information beyond the quality-only feature set.

Full-grid optimization further improves M1 across all
evaluated missingness groups.

These results motivate subsequent channel ablation,
group-aware uncertainty estimation, and detailed error
analysis.

They do not independently establish the contribution of
individual physiological features or channels.

## 10. Limitations

- This is a descriptive analysis of existing out-of-fold
  predictions.
- No subgroup confidence intervals or formal H3 hypothesis
  tests were calculated in this analysis.
- Segments originating from the same source record may
  exhibit statistical dependence.
- Missingness groups from different channels overlap and
  should not be interpreted as independent populations.
- Missingness is only one dimension of signal quality.
- UA group sizes are unequal because of tied missingness
  values.
- AFM lacks meaningful observed movement variability.
- The strong predictive performance warrants continued
  feature provenance and leakage assessment.
- The findings do not establish causal relationships,
  clinical diagnostic validity, or external generalization.

## 11. Generated Artifacts

### Tables

- segment_level_errors.csv
- quality_group_summary.csv
- missingness_thresholds.csv
- pilot_vs_full_grid_quality.csv

### Figures

- fhr_disagreement.png
- fhr_model_mae.png
- ua_disagreement.png
- ua_model_mae.png
- afm_disagreement.png
- afm_model_mae.png
- pilot_vs_full_grid_m1_mae.png
- full_grid_mae_improvement.png

## 12. Conclusion

The full-grid Scenario A feasibility results support the
previous descriptive finding that M1 outperforms the
quality-only K1 baseline across FHR, UA, and AFM missingness
groups.

M1 achieved approximately 68.50% lower overall
segment-weighted MAE than K1 and improved relative to
its pilot results in all nine evaluated groups.

The findings support further investigation of signal-derived
features for expert disagreement prediction, subject to
formal statistical validation and methodological limitations.
