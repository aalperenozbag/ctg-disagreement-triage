# Round 3 — Full-Grid Random Forest and 1D-CNN Experiments

## 1. Objectives and Scope

The objective of Round 3 was to complete the full-grid
Scenario A experiments for Random Forest (RF) and a
one-dimensional convolutional neural network (1D-CNN),
validate their experimental outputs, and compare their
performance with the established reference models.

The prediction target was D_SD, defined as the sample
standard deviation of the three expert ratings.

This report covers Scenario A only. Scenario B experiments,
channel ablation, budget-based triage evaluation, and
detailed error-case analysis are outside the current scope.

## 2. Dataset and Experimental Protocol

| Property | Value |
|---|---:|
| CTG segments | 3,701 |
| Source record groups | 1,357 |
| Samples per channel | 1,024 |
| Sampling frequency | 1 Hz |
| Signal channels | FHR, UA, AFM |
| Signal-derived tabular features | 90 |
| Repeats | 3 |
| Outer folds per repeat | 5 |
| Inner folds per outer fold | 3 |
| Total outer folds per model | 15 |
| Total inner partitions | 45 |
| Random seeds | 42, 43, 44 |

The official group-aware nested cross-validation
partitions were retained.

Source record groups were kept disjoint between training
and evaluation partitions. Source groups should not be
interpreted as independently verified patient identities.

Doctor-derived disagreement variables were excluded
from Scenario A model inputs.

The high-disagreement threshold was calculated from the
outer-training target distribution using its 80th percentile.

Outer-test targets were not used for hyperparameter
selection or epoch selection.

## 3. Reproducibility Infrastructure

The RF and CNN experiment infrastructure was extended
to support:

- Experiment manifests.
- Input and implementation SHA-256 checksums.
- Environment and package version recording.
- Random seed recording.
- Model settings for individual outer folds.
- Atomic result-table writes.
- Completed-fold checkpoints.
- Resume validation at outer-fold boundaries.
- Prediction and metric export.

The infrastructure implementation commit was:

`9f70ca3cbe9b09fa7888c512e007b21076257d9c`

Checkpoint files contain completed-fold result tables,
rather than serialized trained model weights.

The RF and CNN experiments were executed independently.

## 4. Random Forest Methodology

Random Forest was trained using the 90 signal-derived
tabular features.

The preprocessing pipeline included:

1. Median imputation fitted on training data.
2. Zero-variance feature removal fitted on training data.
3. Random Forest regression.

Hyperparameter selection was based on mean inner-fold MAE.

The predefined search contained 12 configurations drawn
from the following parameter values:

- Number of trees: 300, 500, 800.
- Maximum depth: 4, 8, 16, unrestricted.
- Minimum samples per leaf: 1, 5, 20.

This was a predefined 12-configuration search rather
than an exhaustive Cartesian product.

After inner-fold selection, the selected configuration
was refitted using the complete outer-training partition.

## 5. RF Hyperparameter Selection

| Selected configuration | Outer folds |
|---|---:|
| 500 trees, unrestricted depth, leaf size 1 | 14 |
| 300 trees, depth 16, leaf size 1 | 1 |

The 12 configurations were evaluated for each of the
15 outer folds, producing 180 configuration-level
inner-validation summaries.

The most frequently selected configuration achieved
a mean inner MAE of approximately 0.635028.

The second configuration achieved a mean inner MAE
of approximately 0.636358.

The average difference between the best and second-best
configuration within each outer fold was approximately
0.001471 MAE.

The small selection margins indicate that the two leading
configurations performed similarly within the predefined
search space. They do not establish a global optimum.

![RF hyperparameter selection](../rf_full_grid_analysis/hyperparameter_selection.png)

![RF grid performance](../rf_full_grid_analysis/hyperparameter_grid_mae.png)

## 6. RF Feature Importance Analysis

The training-only variance filter retained 86 of the
90 signal-derived features in every outer fold.

The following four features were excluded consistently:

- afm_is_constant
- afm_std
- fhr_brady_runs_ge600s
- fhr_processed_outlier_ratio

Independent training-partition checks confirmed that
these features had zero variance after median imputation.

### 6.1 Leading Features

| Feature | Mean importance (%) |
|---|---:|
| fhr_range | 43.6182 |
| fhr_cv | 18.2135 |
| fhr_min | 11.9656 |
| fhr_q05 | 5.0875 |
| fhr_pct_below110 | 1.9865 |

The three leading features accounted for approximately
73.80% of total impurity-based importance.

The ten leading features accounted for approximately
88.99%, and the twenty leading features accounted for
approximately 93.94%.

![RF feature importance](../rf_full_grid_analysis/feature_importance_top20.png)

![Cumulative importance](../rf_full_grid_analysis/cumulative_feature_importance.png)

### 6.2 Channel-Level Importance

| Feature group | Mean importance (%) |
|---|---:|
| FHR | 95.7627 |
| UA | 3.5236 |
| AFM | 0.4362 |
| Cross-channel | 0.2775 |

![Channel importance](../rf_full_grid_analysis/channel_importance.png)

These values describe the allocation of impurity-based
importance within the fitted RF models.

They do not establish causal relationships, independent
channel contributions, or clinical relevance.

Channel ablation experiments are required to assess
the predictive contribution of individual channels.

## 7. 1D-CNN Architecture and Training

The CNN used three input channels with 1,024 samples
per segment.

FHR and UA were represented as normalized signals.
AFM was represented using an availability mask because
its observed values did not contain meaningful amplitude
variability in this dataset.

The architecture consisted of:

| Component | Configuration |
|---|---|
| Input | 3 x 1024 |
| Convolution block 1 | 32 filters |
| Convolution block 2 | 64 filters |
| Convolution block 3 | 128 filters |
| Convolution block 4 | 128 filters |
| Kernel size | 7 |
| Activation | ReLU |
| Normalization | Batch normalization |
| Pooling | Max pooling |
| Final pooling | Global average pooling |
| Dropout | 0.3 |
| Output | Single regression value |

The model contained 188,225 trainable parameters.

Training settings:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Huber loss |
| Huber delta | 1.0 |
| Batch size | 32 |
| Maximum inner-training epochs | 100 |
| Early stopping patience | 15 |
| Selection metric | Inner-validation MAE |
| Training crop length | 900 |
| Amplitude scaling | 0.95 to 1.05 |
| Device | Apple MPS |
| Configured CPU threads | 4 |

Random cropping and amplitude augmentation were applied
during training only.

Validation and outer-test evaluation did not use
training augmentation.

The final outer-training model was fitted using the
median selected epoch from the three inner folds.

## 8. Early Stopping and Epoch Selection

All 45 inner-training runs completed successfully.

| Property | Value |
|---|---:|
| Inner-training runs | 45 |
| Runs stopped by early stopping | 45 |
| Runs reaching the 100-epoch cap | 0 |
| Mean best epoch | 34.16 |
| Median best epoch | 32 |
| Minimum best epoch | 14 |
| Maximum best epoch | 75 |
| Mean executed inner epochs | 49.16 |
| Mean selected outer-refit epochs | 34.40 |
| Outer-refit epoch range | 25–44 |

A total of 2,212 inner-training epochs were executed,
compared with a hypothetical maximum of 4,500 epochs.

The unused epoch budget was 2,288 epochs, corresponding
to 50.84% of the configured maximum.

This percentage describes unused epoch capacity and
should not be interpreted as a measured reduction
in wall-clock training time.

The 15 outer refits executed a total of 516 epochs.

The complete training history contained 2,728 epoch records.

![Epoch distribution](../cnn_full_grid_analysis/epoch_distribution.png)

![Outer selected epochs](../cnn_full_grid_analysis/outer_selected_epochs.png)

![Early stopping efficiency](../cnn_full_grid_analysis/early_stopping_efficiency.png)

### 8.1 Validation Learning Behaviour

Mean first-epoch validation MAE was approximately 5.872365.

Mean best validation MAE was approximately 1.410297.

The mean absolute improvement was approximately 4.462068.

The mean per-run relative improvement was 75.33%.

The ratio calculated from the two aggregate means gives
a relative improvement of approximately 75.98%.

These are different aggregation methods and should
not be treated as interchangeable.

The mean increase from best to final validation MAE
was approximately 0.212269.

![Validation improvement](../cnn_full_grid_analysis/validation_mae_improvement.png)

![Representative learning curves](../cnn_full_grid_analysis/representative_learning_curves.png)

Early stopping behaviour supports the use of
validation-based epoch selection.

It does not independently establish the absence
of overfitting.

## 9. Train-Only Normalization Validation

CNN normalization parameters were independently
recomputed using the corresponding training partitions.

The validation covered:

- 45 inner-training normalizers.
- 15 outer-training normalizers.
- 60 normalizers in total.
- 120 channel-level normalization checks.

All checks passed.

The maximum observed differences between recomputed
and recorded normalization statistics were approximately:

- Mean: 3.55e-15.
- Standard deviation: 1.78e-15.

Missing FHR and UA values were filled with zero after
normalization.

AFM was represented as a binary availability mask.

![Normalization distribution](../cnn_full_grid_analysis/normalization_distribution.png)

## 10. Scenario A Comparative Results

The comparison included five established models from
the Stage 6 full-grid experiment and the independently
trained RF and CNN models.

All seven models used matching outer-fold identifiers,
seeds, training sizes, test sizes, and high-disagreement
thresholds.

The evaluation contained:

- Seven models.
- Fifteen outer folds per model.
- 105 fold-level metric records.
- 11,103 predictions per model.
- 77,721 prediction records in total.

Prediction keys, reference targets, and high-disagreement
labels were independently checked against the official
evaluation partitions.

Saved metrics were independently recomputed from the
prediction records.

### 10.1 Comparative Performance

Values are mean plus or minus sample standard deviation
across the 15 outer folds.

| Model | MAE | RMSE | Spearman | AP |
|---|---:|---:|---:|---:|
| M1 | 0.4598 ± 0.0203 | 0.6368 ± 0.0354 | 0.9743 ± 0.0029 | 0.9512 ± 0.0093 |
| RF | 0.5867 ± 0.0304 | 0.8323 ± 0.0502 | 0.9576 ± 0.0061 | 0.9293 ± 0.0136 |
| K1 | 1.4586 ± 0.0606 | 1.9013 ± 0.0807 | 0.7411 ± 0.0243 | 0.7112 ± 0.0302 |
| CNN | 1.5085 ± 0.1174 | 2.0881 ± 0.1490 | 0.8411 ± 0.0262 | 0.8046 ± 0.0334 |
| K2 | 2.0843 ± 0.0832 | 2.9045 ± 0.0968 | 0.3561 ± 0.0349 | 0.1997 ± 0.0217 |
| K3 | 2.1246 ± 0.0771 | 2.9244 ± 0.1129 | 0.3665 ± 0.0341 | 0.1889 ± 0.0197 |
| K0 | 2.3353 ± 0.0859 | 3.0354 ± 0.0979 | Undefined | 0.1993 ± 0.0144 |

Spearman correlation was undefined for K0 because
its predictions were constant within individual folds.

K0 was therefore excluded from the Spearman ranking.

![Model performance overview](../scenario_a_model_comparison/model_performance_overview.png)

![Fold distributions](../scenario_a_model_comparison/model_fold_distributions.png)

![Metric rankings](../scenario_a_model_comparison/model_metric_rankings.png)

### 10.2 Interpretation

M1 achieved the strongest mean performance across
all four evaluation metrics.

RF ranked second across all four metrics.

CNN ranked fourth for MAE and RMSE, and third for
Spearman correlation and Average Precision.

CNN achieved stronger ranking performance than K1
despite having higher mean regression errors.

This distinction is relevant to disagreement triage,
where identifying and prioritizing high-disagreement
segments may be important in addition to estimating
the absolute disagreement magnitude.

Budget-based triage performance remains to be evaluated.

## 11. Paired Outer-Fold Comparisons

The following table reports the number of outer folds
in which the first model outperformed the second.

| Comparison | MAE | RMSE | Spearman | AP |
|---|---:|---:|---:|---:|
| RF vs M1 | 0/15 | 0/15 | 0/15 | 0/15 |
| RF vs K1 | 15/15 | 15/15 | 15/15 | 15/15 |
| RF vs K2 | 15/15 | 15/15 | 15/15 | 15/15 |
| CNN vs M1 | 0/15 | 0/15 | 0/15 | 0/15 |
| CNN vs K1 | 8/15 | 1/15 | 15/15 | 15/15 |
| CNN vs K2 | 15/15 | 15/15 | 15/15 | 15/15 |
| RF vs CNN | 15/15 | 15/15 | 15/15 | 15/15 |

![Paired fold wins](../scenario_a_model_comparison/paired_model_win_heatmap.png)

RF reduced mean MAE by approximately 59.77% relative
to K1 and 61.10% relative to CNN.

Compared with K1, CNN increased mean Spearman
correlation by approximately 0.099968 and Average
Precision by approximately 0.093421.

These comparisons are descriptive.

Repeated cross-validation folds are not independent
statistical observations. Fold-win counts and
fold-level standard deviations are not substitutes
for group-aware confidence intervals.

## 12. Signal Quality and Expert Disagreement

The previously completed full-grid quality analysis
compared K1 and M1 across nine descriptive missingness
strata covering FHR, UA, and AFM.

M1 achieved lower segment-level mean absolute error
than K1 in all nine strata.

The overall segment-weighted MAE values were:

| Model | Segment-weighted MAE |
|---|---:|
| K1 | 1.457698 |
| M1 | 0.459156 |

The corresponding relative reduction was approximately
68.50%.

These segment-weighted values differ slightly from
the equal-fold means reported in Section 10 because
the aggregation methods are different.

FHR missingness was positively associated with
expert disagreement. UA showed a weaker positive
association, while AFM showed an inverse association.

The AFM channel had substantial missingness and
constant observed values. Its interpretation was
therefore restricted to availability and quality
information.

The quality-stratified results are descriptive and
do not establish causal relationships or complete
the formal H3 evaluation.

Detailed findings:

[Full-grid signal quality report](../quality_model_analysis_full_grid/quality_model_findings_full_grid.md)

## 13. Team Statistical Evidence

The independent team bootstrap analysis compared
M1 against K2 using the Stage 6 full-grid predictions.

The procedure used:

- 1,357 source record groups.
- 15 outer folds.
- 11,103 paired prediction records.
- 2,000 percentile bootstrap draws.
- 95% confidence intervals.
- Random seed 42.
- Paired group resampling across repeats.
- Equal outer-fold metric aggregation.
- Fixed predictions without model refitting.

All 2,000 bootstrap draws were valid.

| Metric | Difference M1 - K2 | 95% CI |
|---|---:|---|
| MAE | -1.624520 | [-1.711910, -1.557133] |
| AP | +0.751480 | [0.730897, 0.764861] |

Both difference intervals excluded zero.

The AP improvement exceeded the predefined practical
continuation threshold of 0.05.

The statistical continuation criterion was therefore
satisfied for the evaluated M1 and K2 predictions.

These confidence intervals apply to M1 versus K2 only.
They do not establish statistical significance for
RF or CNN comparisons.

The bootstrap analysis used fixed predictions and
does not capture all sources of model-training
uncertainty.

The recorded bootstrap manifest remains:

`full_grid_recorded_pending_review`

Its supervisor approval field is false and requires
team reconciliation with the reported supervisor
decision.

Team statistical outputs:

[Paired bootstrap comparison](../../results/2026-12-16/mine-feasibility-full-grid/paired_comparison.csv)

[Bootstrap manifest](../../results/2026-12-16/mine-feasibility-full-grid/run.json)

### 13.1 RF and CNN Stage 7 Integration

The completed Scenario A RF and CNN predictions
were validated using the shared Stage 7 reporting
infrastructure.

All 22,206 held-out prediction rows were accepted,
with 11,103 predictions per model.

The validation confirmed:

- 3,701 unique segments.
- 1,357 source groups.
- 15 outer folds per model.
- Repeat seeds 42, 43, and 44.
- Scenario A and target D_SD.
- Agreement with the shared fold assignments.
- Agreement with previously saved fold metrics.
- Successful input checksum verification.

The shared Stage 7 bootstrap implementation was
used to calculate model-specific confidence intervals.

The protocol used:

- 2,000 source-group bootstrap draws.
- Seed 42.
- Percentile 95% confidence intervals.
- Preservation of repeated observations within groups.
- Equal-fold metric aggregation.

All 2,000 draws were valid for every reported metric
for both models.

### 13.2 RF and CNN Bootstrap Results

Each cell reports the mean and sample standard
deviation across 15 outer folds, followed by the
95% source-group bootstrap confidence interval.

| Metric | RF | CNN |
|---|---|---|
| MAE | 0.587 ± 0.030 [0.568, 0.608] | 1.508 ± 0.117 [1.460, 1.574] |
| RMSE | 0.832 ± 0.050 [0.796, 0.866] | 2.088 ± 0.149 [2.018, 2.173] |
| Spearman | 0.958 ± 0.006 [0.953, 0.962] | 0.841 ± 0.026 [0.831, 0.850] |
| AP | 0.929 ± 0.014 [0.914, 0.942] | 0.805 ± 0.033 [0.778, 0.833] |

Random Forest achieved better observed performance
than CNN across all four metrics.

The model-specific confidence intervals did not
overlap. However, these intervals are not a direct
paired confidence interval for the difference
between the two models.

No formal paired significance claim is made here.

### 13.3 Bootstrap Reproducibility

The bootstrap analysis was repeated using Python
3.11.18 and the shared Stage 7 implementation.

Both generated CSV files had identical SHA256
checksums before and after regeneration.

The analysis used fixed held-out predictions and
did not require model retraining.

Artifacts:

- [RF/CNN Table 2 results](../scenario_a_model_comparison/table2_rf_cnn.csv)
- [Validated fold metrics](../scenario_a_model_comparison/validated_metrics_rf_cnn.csv)
- [Bootstrap analysis script](../../src/analyze_rf_cnn_bootstrap.py)

These artifacts provide the Scenario A RF/CNN
handoff for the official team Table 2. They do not
replace the complete team report.

## 14. Computational Performance

Experiments were executed on an Apple Silicon
MacBook Air using Python 3.11.18.

RF used CPU execution with four configured threads.

CNN used Apple MPS acceleration with four configured
CPU threads.

| Property | RF | CNN |
|---|---:|---:|
| Full-run wall time (seconds) | 3597.37 | 3673.22 |
| Approximate wall time (minutes) | 59.96 | 61.22 |
| Maximum resident set size (MiB) | 409.4 | 920.1 |
| Recorded swaps | 0 | 0 |

These are process-level measurements from the
completed experiment runs.

The RF and CNN workloads differ substantially,
and the reported times should not be interpreted
as a controlled hardware-efficiency comparison.

MPS memory usage may not be fully represented by
the process resident set size.

CNN inner-epoch timing totalled approximately
2703.66 seconds, while outer-refit epoch timing
totalled approximately 797.29 seconds.

## 15. Limitations and Pending Reviews

The following limitations remain relevant:

1. The dataset contains ratings from only three experts.
2. External validation has not been completed.
3. Source groups are not verified patient identifiers.
4. AFM amplitude variability is unavailable.
5. Impurity-based importance does not establish causality.
6. Channel ablation remains to be completed.
7. Model-specific RF and CNN group-bootstrap intervals
   are available. Paired confidence intervals for the
   differences between models remain unavailable.
8. Fold-level variability is not a confidence interval.
9. No clinical diagnostic validity has been established.
10. CPU/MPS numerical equivalence remains unverified.
11. The CNN maximum epoch budget requires explicit
    team confirmation.
12. The earlier M1 versus K2 bootstrap used Python
    3.12.10. The RF/CNN experiments and their bootstrap
    analysis used Python 3.11.18.
13. Environment-level numerical equivalence remains
    to be established.
14. Scenario B and budget-based triage experiments
    remain outside the scope of this report.
15. Alperen reported supervisor approval on 16 December
    for Scenario A as primary and Scenario B as
    supplementary. The earlier feasibility manifest
    retains its historical pending approval status.

The absence of identical cross-group raw signal
triplets or feature vectors is a useful integrity
check but does not prove the absence of every
possible form of information leakage.

The findings concern expert disagreement prediction,
not fetal diagnosis or clinical outcome prediction.

## 16. Deliverables and Reproducibility

### 16.1 Experiment Outputs

- results/2026-12-16/ceyda-rf-scenario-a/
- results/2026-12-16/ceyda-cnn-scenario-a/

### 16.2 Analysis Outputs

| Directory | CSV | PNG | Markdown |
|---|---:|---:|---:|
| quality_model_analysis_full_grid | 4 | 8 | 1 |
| rf_full_grid_analysis | 6 | 5 | 0 |
| cnn_full_grid_analysis | 5 | 6 | 0 |
| scenario_a_model_comparison | 7 | 8 | 0 |
| Total | 22 | 27 | 1 |

The table excludes this Round 3 report.

### 16.3 Analysis Scripts

- src/analyze_quality_full_grid.py
- src/compare_quality_full_grid.py
- src/visualize_quality_full_grid.py
- src/analyze_rf_full_grid.py
- src/analyze_cnn_full_grid.py
- src/compare_scenario_a_models.py
- src/visualize_scenario_a_models.py
- src/analyze_rf_cnn_bootstrap.py

### 16.4 Reproduction Commands

Run from the repository root using the appropriate
Python environment and verified experiment inputs.

```bash
python -u src/analyze_quality_full_grid.py
python -u src/compare_quality_full_grid.py
MPLBACKEND=Agg python -u src/visualize_quality_full_grid.py

MPLBACKEND=Agg python -u src/analyze_rf_full_grid.py
MPLBACKEND=Agg python -u src/analyze_cnn_full_grid.py

python -u src/compare_scenario_a_models.py
MPLBACKEND=Agg python -u src/visualize_scenario_a_models.py
python -u -m src.analyze_rf_cnn_bootstrap
```

The analysis commands regenerate report artifacts
from existing experiment results without retraining
the models.

## 17. Round 3 Status

The Scenario A RF and CNN full-grid experiments
have been completed.

Prediction alignment, metric recomputation, checkpoint
integrity, hyperparameter selection, feature importance,
epoch selection, and normalization checks have passed.

Comparative tables and figures have been generated.

The latest origin/main changes were integrated into
the Ceyda branch without altering the committed
RF/CNN experiment artifacts.

All 91 repository-wide automated tests passed
after the integration.

The shared Stage 7 validation accepted all 22,206
RF/CNN prediction rows and reproduced the saved
metrics for all 30 model-specific outer folds.

Model-specific bootstrap confidence intervals were
computed and reproduced with identical CSV checksums.

Result publication, pull request review, official
team Table 2 refresh, and pending methodological
approvals remain necessary for formal closure.

The comparison table in this report is a supporting
analysis artifact and does not replace the official
team Table 2.
