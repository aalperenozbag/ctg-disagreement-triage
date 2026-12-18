# Turn 6 - Channel Ablation Findings

## 1. Objective

Evaluate the incremental predictive contribution of FHR, UA and AFM-related information using RF and CNN models.

Scenario A is the primary analysis. Scenario B reader rotations are supplementary analyses.

## 2. Experimental Design

- 3,701 CTG segments.
- 1,357 source-record groups.
- 16 new ablation experiments.
- 8 reused legacy full-channel baselines.
- 24 completed experiments.
- 360 evaluated outer folds.
- 266,472 held-out prediction rows.
- Three repetitions, five outer folds and three inner folds.

## 3. Statistical Methodology

Performance was aggregated using equal-weight outer-fold means.
Uncertainty was estimated using 2,000 paired source-record-group bootstrap draws with seed 42 and nominal 95% percentile intervals.

Predictions were held fixed during bootstrap resampling.
Differences are calculated as candidate minus baseline.

## 4. Overall Performance

| Model | Scenario | Condition | MAE | RMSE | Spearman | AP |
|---|---|---|---:|---:|---:|---:|
| CNN | a | fhr_only | 1.570143 | 2.157075 | 0.839924 | 0.799052 |
| CNN | a | fhr_ua | 1.552634 | 2.122111 | 0.838699 | 0.798882 |
| CNN | a | full | 1.508489 | 2.088066 | 0.841086 | 0.804639 |
| CNN | b-doctor1 | fhr_only | 1.528671 | 2.049946 | 0.846201 | 0.794052 |
| CNN | b-doctor1 | fhr_ua | 1.630647 | 2.164197 | 0.836897 | 0.792412 |
| CNN | b-doctor1 | full | 1.661364 | 2.217439 | 0.836573 | 0.803045 |
| CNN | b-doctor2 | fhr_only | 2.048110 | 2.611551 | 0.811250 | 0.710459 |
| CNN | b-doctor2 | fhr_ua | 1.972363 | 2.512633 | 0.809183 | 0.704251 |
| CNN | b-doctor2 | full | 2.074238 | 2.644516 | 0.804593 | 0.702198 |
| CNN | b-doctor3 | fhr_only | 2.227627 | 3.207339 | 0.858035 | 0.893824 |
| CNN | b-doctor3 | fhr_ua | 2.205688 | 3.206256 | 0.863178 | 0.900689 |
| CNN | b-doctor3 | full | 2.316225 | 3.295880 | 0.857283 | 0.895362 |
| RF | a | fhr_only | 0.588131 | 0.850532 | 0.953303 | 0.917600 |
| RF | a | fhr_ua | 0.584324 | 0.828825 | 0.958040 | 0.928194 |
| RF | a | full | 0.586737 | 0.832312 | 0.957637 | 0.929328 |
| RF | b-doctor1 | fhr_only | 0.496256 | 0.820186 | 0.958760 | 0.929878 |
| RF | b-doctor1 | fhr_ua | 0.443010 | 0.706134 | 0.974668 | 0.951506 |
| RF | b-doctor1 | full | 0.445184 | 0.710330 | 0.974328 | 0.951351 |
| RF | b-doctor2 | fhr_only | 0.673881 | 1.035165 | 0.962754 | 0.918836 |
| RF | b-doctor2 | fhr_ua | 0.625189 | 0.956067 | 0.973451 | 0.938148 |
| RF | b-doctor2 | full | 0.627011 | 0.960012 | 0.973344 | 0.938056 |
| RF | b-doctor3 | fhr_only | 0.652815 | 1.145275 | 0.972059 | 0.958004 |
| RF | b-doctor3 | fhr_ua | 0.568779 | 0.977559 | 0.983223 | 0.976244 |
| RF | b-doctor3 | full | 0.572235 | 0.982026 | 0.983089 | 0.975770 |

## 5. Random Forest Findings

Adding UA reduced observed MAE in all four tasks.
In Scenario A, the MAE difference interval included zero, while RMSE, Spearman and AP favored FHR + UA.

All four metrics improved in the three Scenario B rotations, with nominal difference intervals excluding zero.

Adding AFM-related information increased MAE in all four RF tasks. The differences were small.

## 6. CNN Findings

CNN channel contributions were task-dependent.

- Scenario A: UA and AFM availability reduced MAE and RMSE.
- Doctor 1: adding UA increased MAE and RMSE.
- Doctor 2: adding UA reduced MAE and RMSE.
- Doctor 3: all UA-related difference intervals included zero.
- Adding AFM availability increased MAE and RMSE in all three Scenario B rotations.

## 7. Paired Bootstrap Results

| Model | Scenario | Baseline | Candidate | Metric | Difference | 95% CI |
|---|---|---|---|---|---:|---|
| RF | a | fhr_only | fhr_ua | mae | -0.003807 | [-0.012064, +0.004000] |
| RF | a | fhr_only | fhr_ua | rmse | -0.021707 | [-0.036952, -0.006377] |
| RF | a | fhr_only | fhr_ua | spearman | +0.004737 | [+0.002459, +0.007295] |
| RF | a | fhr_only | fhr_ua | pr_auc_ap | +0.010594 | [+0.006151, +0.015601] |
| RF | a | fhr_ua | full | mae | +0.002413 | [+0.001247, +0.003579] |
| RF | a | fhr_ua | full | rmse | +0.003488 | [+0.001571, +0.005644] |
| RF | a | fhr_ua | full | spearman | -0.000403 | [-0.000587, -0.000239] |
| RF | a | fhr_ua | full | pr_auc_ap | +0.001134 | [-0.000098, +0.002828] |
| RF | a | fhr_only | full | mae | -0.001394 | [-0.009380, +0.006291] |
| RF | a | fhr_only | full | rmse | -0.018219 | [-0.033776, -0.002230] |
| RF | a | fhr_only | full | spearman | +0.004334 | [+0.002053, +0.006886] |
| RF | a | fhr_only | full | pr_auc_ap | +0.011728 | [+0.007042, +0.016978] |
| RF | b-doctor1 | fhr_only | fhr_ua | mae | -0.053247 | [-0.066642, -0.039896] |
| RF | b-doctor1 | fhr_only | fhr_ua | rmse | -0.114052 | [-0.151817, -0.075906] |
| RF | b-doctor1 | fhr_only | fhr_ua | spearman | +0.015908 | [+0.010732, +0.021473] |
| RF | b-doctor1 | fhr_only | fhr_ua | pr_auc_ap | +0.021628 | [+0.014055, +0.029979] |
| RF | b-doctor1 | fhr_ua | full | mae | +0.002174 | [+0.001117, +0.003241] |
| RF | b-doctor1 | fhr_ua | full | rmse | +0.004195 | [+0.002028, +0.006708] |
| RF | b-doctor1 | fhr_ua | full | spearman | -0.000340 | [-0.000497, -0.000192] |
| RF | b-doctor1 | fhr_ua | full | pr_auc_ap | -0.000155 | [-0.000790, +0.000572] |
| RF | b-doctor1 | fhr_only | full | mae | -0.051073 | [-0.064567, -0.037722] |
| RF | b-doctor1 | fhr_only | full | rmse | -0.109857 | [-0.147695, -0.071887] |
| RF | b-doctor1 | fhr_only | full | spearman | +0.015568 | [+0.010440, +0.021135] |
| RF | b-doctor1 | fhr_only | full | pr_auc_ap | +0.021473 | [+0.014081, +0.029589] |
| RF | b-doctor2 | fhr_only | fhr_ua | mae | -0.048692 | [-0.062498, -0.034476] |
| RF | b-doctor2 | fhr_only | fhr_ua | rmse | -0.079098 | [-0.117837, -0.036863] |
| RF | b-doctor2 | fhr_only | fhr_ua | spearman | +0.010696 | [+0.006723, +0.014564] |
| RF | b-doctor2 | fhr_only | fhr_ua | pr_auc_ap | +0.019312 | [+0.012280, +0.027286] |
| RF | b-doctor2 | fhr_ua | full | mae | +0.001822 | [+0.000353, +0.003392] |
| RF | b-doctor2 | fhr_ua | full | rmse | +0.003945 | [-0.000048, +0.008875] |
| RF | b-doctor2 | fhr_ua | full | spearman | -0.000107 | [-0.000276, +0.000048] |
| RF | b-doctor2 | fhr_ua | full | pr_auc_ap | -0.000092 | [-0.000976, +0.001075] |
| RF | b-doctor2 | fhr_only | full | mae | -0.046870 | [-0.060864, -0.032341] |
| RF | b-doctor2 | fhr_only | full | rmse | -0.075153 | [-0.113463, -0.033482] |
| RF | b-doctor2 | fhr_only | full | spearman | +0.010589 | [+0.006572, +0.014477] |
| RF | b-doctor2 | fhr_only | full | pr_auc_ap | +0.019220 | [+0.011924, +0.027300] |
| RF | b-doctor3 | fhr_only | fhr_ua | mae | -0.084036 | [-0.101756, -0.065420] |
| RF | b-doctor3 | fhr_only | fhr_ua | rmse | -0.167716 | [-0.215837, -0.118907] |
| RF | b-doctor3 | fhr_only | fhr_ua | spearman | +0.011164 | [+0.007764, +0.014728] |
| RF | b-doctor3 | fhr_only | fhr_ua | pr_auc_ap | +0.018239 | [+0.011967, +0.025265] |
| RF | b-doctor3 | fhr_ua | full | mae | +0.003457 | [+0.002068, +0.004768] |
| RF | b-doctor3 | fhr_ua | full | rmse | +0.004467 | [+0.001750, +0.007177] |
| RF | b-doctor3 | fhr_ua | full | spearman | -0.000135 | [-0.000278, +0.000005] |
| RF | b-doctor3 | fhr_ua | full | pr_auc_ap | -0.000473 | [-0.001288, +0.000106] |
| RF | b-doctor3 | fhr_only | full | mae | -0.080579 | [-0.098082, -0.062281] |
| RF | b-doctor3 | fhr_only | full | rmse | -0.163249 | [-0.211900, -0.113938] |
| RF | b-doctor3 | fhr_only | full | spearman | +0.011030 | [+0.007634, +0.014613] |
| RF | b-doctor3 | fhr_only | full | pr_auc_ap | +0.017766 | [+0.011586, +0.024737] |
| CNN | a | fhr_only | fhr_ua | mae | -0.017509 | [-0.036124, -0.000255] |
| CNN | a | fhr_only | fhr_ua | rmse | -0.034964 | [-0.054868, -0.016724] |
| CNN | a | fhr_only | fhr_ua | spearman | -0.001226 | [-0.007428, +0.005392] |
| CNN | a | fhr_only | fhr_ua | pr_auc_ap | -0.000170 | [-0.010690, +0.009944] |
| CNN | a | fhr_ua | full | mae | -0.044145 | [-0.059568, -0.028447] |
| CNN | a | fhr_ua | full | rmse | -0.034045 | [-0.049695, -0.017763] |
| CNN | a | fhr_ua | full | spearman | +0.002387 | [-0.001718, +0.006714] |
| CNN | a | fhr_ua | full | pr_auc_ap | +0.005757 | [-0.002921, +0.015217] |
| CNN | a | fhr_only | full | mae | -0.061654 | [-0.079054, -0.045658] |
| CNN | a | fhr_only | full | rmse | -0.069009 | [-0.087832, -0.050291] |
| CNN | a | fhr_only | full | spearman | +0.001161 | [-0.004869, +0.008178] |
| CNN | a | fhr_only | full | pr_auc_ap | +0.005587 | [-0.004717, +0.016677] |
| CNN | b-doctor1 | fhr_only | fhr_ua | mae | +0.101977 | [+0.085010, +0.120352] |
| CNN | b-doctor1 | fhr_only | fhr_ua | rmse | +0.114251 | [+0.094674, +0.135352] |
| CNN | b-doctor1 | fhr_only | fhr_ua | spearman | -0.009304 | [-0.014845, -0.003445] |
| CNN | b-doctor1 | fhr_only | fhr_ua | pr_auc_ap | -0.001640 | [-0.012055, +0.007863] |
| CNN | b-doctor1 | fhr_ua | full | mae | +0.030716 | [+0.008955, +0.052183] |
| CNN | b-doctor1 | fhr_ua | full | rmse | +0.053242 | [+0.029346, +0.076632] |
| CNN | b-doctor1 | fhr_ua | full | spearman | -0.000324 | [-0.005309, +0.005131] |
| CNN | b-doctor1 | fhr_ua | full | pr_auc_ap | +0.010633 | [+0.001668, +0.021070] |
| CNN | b-doctor1 | fhr_only | full | mae | +0.132693 | [+0.109205, +0.156494] |
| CNN | b-doctor1 | fhr_only | full | rmse | +0.167493 | [+0.141151, +0.193543] |
| CNN | b-doctor1 | fhr_only | full | spearman | -0.009628 | [-0.016195, -0.002345] |
| CNN | b-doctor1 | fhr_only | full | pr_auc_ap | +0.008993 | [-0.002066, +0.020535] |
| CNN | b-doctor2 | fhr_only | fhr_ua | mae | -0.075747 | [-0.098571, -0.050062] |
| CNN | b-doctor2 | fhr_only | fhr_ua | rmse | -0.098918 | [-0.123957, -0.071996] |
| CNN | b-doctor2 | fhr_only | fhr_ua | spearman | -0.002067 | [-0.007082, +0.002716] |
| CNN | b-doctor2 | fhr_only | fhr_ua | pr_auc_ap | -0.006208 | [-0.018032, +0.004645] |
| CNN | b-doctor2 | fhr_ua | full | mae | +0.101875 | [+0.075168, +0.128163] |
| CNN | b-doctor2 | fhr_ua | full | rmse | +0.131883 | [+0.102492, +0.160095] |
| CNN | b-doctor2 | fhr_ua | full | spearman | -0.004590 | [-0.009724, +0.000773] |
| CNN | b-doctor2 | fhr_ua | full | pr_auc_ap | -0.002053 | [-0.011884, +0.009010] |
| CNN | b-doctor2 | fhr_only | full | mae | +0.026128 | [+0.001417, +0.050875] |
| CNN | b-doctor2 | fhr_only | full | rmse | +0.032965 | [+0.006281, +0.059047] |
| CNN | b-doctor2 | fhr_only | full | spearman | -0.006657 | [-0.012043, -0.001311] |
| CNN | b-doctor2 | fhr_only | full | pr_auc_ap | -0.008261 | [-0.018981, +0.003262] |
| CNN | b-doctor3 | fhr_only | fhr_ua | mae | -0.021939 | [-0.052716, +0.008168] |
| CNN | b-doctor3 | fhr_only | fhr_ua | rmse | -0.001083 | [-0.033749, +0.033778] |
| CNN | b-doctor3 | fhr_only | fhr_ua | spearman | +0.005143 | [-0.000765, +0.012165] |
| CNN | b-doctor3 | fhr_only | fhr_ua | pr_auc_ap | +0.006865 | [-0.003233, +0.015769] |
| CNN | b-doctor3 | fhr_ua | full | mae | +0.110537 | [+0.087959, +0.132445] |
| CNN | b-doctor3 | fhr_ua | full | rmse | +0.089624 | [+0.067330, +0.109578] |
| CNN | b-doctor3 | fhr_ua | full | spearman | -0.005895 | [-0.009033, -0.002685] |
| CNN | b-doctor3 | fhr_ua | full | pr_auc_ap | -0.005327 | [-0.010639, +0.001157] |
| CNN | b-doctor3 | fhr_only | full | mae | +0.088598 | [+0.060964, +0.115425] |
| CNN | b-doctor3 | fhr_only | full | rmse | +0.088541 | [+0.056277, +0.121642] |
| CNN | b-doctor3 | fhr_only | full | spearman | -0.000752 | [-0.006315, +0.005809] |
| CNN | b-doctor3 | fhr_only | full | pr_auc_ap | +0.001538 | [-0.006894, +0.010165] |

## 8. Bootstrap Summary

- 24 pairwise channel comparisons.
- 96 available metric-specific difference intervals.
- 66 intervals excluding zero.
- 30 intervals including zero.
- 192,000 bootstrap metric-difference rows.
- 2,000 valid draws per metric and comparison.

## 9. Limitations

- AFM represents observation availability and data quality, not fetal movement dynamics.
- Confidence intervals are nominal and not adjusted for multiple comparisons.
- Intervals including zero do not establish equivalence.
- Fixed-prediction bootstrap does not capture full model-retraining uncertainty.
- RF-CNN comparisons are descriptive in this analysis.
- Channel contribution does not establish causal or clinical importance.
- External validation is unavailable.
- Source-record groups are not verified patient identifiers.
- Final academic approval remains pending.

## 10. Reproducibility

- Analysis: `src/analyze_channel_ablation.py`
- Visualization: `src/visualize_channel_ablation.py`
- Results: `reports/channel_ablation_analysis/`

The explicit weighted-sum calculation passed 720 numerical comparisons, with a maximum absolute difference of 2.55e-11.
The shared bootstrap source file was not modified.

## 11. Conclusion

UA provides more consistent predictive benefits for RF than for CNN. AFM availability does not provide consistent improvement across models and prediction tasks.

The findings support model-specific and task-specific channel evaluation.

## 12. Figures

### afm availability contribution mae

![afm availability contribution mae](../reports/channel_ablation_analysis/figures/afm_availability_contribution_mae.png)

### channel performance mae

![channel performance mae](../reports/channel_ablation_analysis/figures/channel_performance_mae.png)

### channel performance pr auc ap

![channel performance pr auc ap](../reports/channel_ablation_analysis/figures/channel_performance_pr_auc_ap.png)

### channel performance rmse

![channel performance rmse](../reports/channel_ablation_analysis/figures/channel_performance_rmse.png)

### channel performance spearman

![channel performance spearman](../reports/channel_ablation_analysis/figures/channel_performance_spearman.png)

### rf cnn channel comparison mae

![rf cnn channel comparison mae](../reports/channel_ablation_analysis/figures/rf_cnn_channel_comparison_mae.png)

### scenario a forest mae

![scenario a forest mae](../reports/channel_ablation_analysis/figures/scenario_a_forest_mae.png)

### scenario a forest pr auc ap

![scenario a forest pr auc ap](../reports/channel_ablation_analysis/figures/scenario_a_forest_pr_auc_ap.png)

### scenario a forest rmse

![scenario a forest rmse](../reports/channel_ablation_analysis/figures/scenario_a_forest_rmse.png)

### scenario a forest spearman

![scenario a forest spearman](../reports/channel_ablation_analysis/figures/scenario_a_forest_spearman.png)

### scenario b forest mae

![scenario b forest mae](../reports/channel_ablation_analysis/figures/scenario_b_forest_mae.png)

### scenario b forest pr auc ap

![scenario b forest pr auc ap](../reports/channel_ablation_analysis/figures/scenario_b_forest_pr_auc_ap.png)

### scenario b forest rmse

![scenario b forest rmse](../reports/channel_ablation_analysis/figures/scenario_b_forest_rmse.png)

### scenario b forest spearman

![scenario b forest spearman](../reports/channel_ablation_analysis/figures/scenario_b_forest_spearman.png)

### ua contribution mae

![ua contribution mae](../reports/channel_ablation_analysis/figures/ua_contribution_mae.png)
