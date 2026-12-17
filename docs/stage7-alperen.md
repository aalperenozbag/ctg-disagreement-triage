# Stage 7 decisions and model protocol, 16 December 2026

Alperen reported supervisor approval on 16 December for A as the primary scenario and B as a supplementary experiment. The older feasibility manifest records the earlier pending decision. The 17 December scoring update below supersedes the original fixed S1 center.

* Use the shared 3 repeats x 5 grouped outer folds, each with 3 grouped inner folds. A predicts D_SD using 90 reviewed signals. B adds only the named first reader and predicts the mean absolute distance of that score from the two other scores. Use the training 80th percentile of the corresponding target in each fold and rotation, including ties. Keep the three B rotations separate and report their unweighted mean.
* Preselect direct XGBoost for S4. Use the six learning rate and depth pairs in config/feasibility.json, subsample 0.8, up to 500 trees, patience 20. Select minimum mean inner MAE and refit for the median best round. Explain these outer predictions with native TreeSHAP. Never select models on outer results.
* Predict doctoravg with five XGBoost fits using the fixed K2 recipe (100 trees, depth 3, rate 0.1). Seeds are the repeat seed plus 0 through 4. S1 and S2 use the same five predictions.
* S3 uses the mean raw missing percentage over FHR and UA (AFM absence has a separate meaning). S5 uses the sample SD of three predicted scores in A. In B use the mean absolute distance of the other two predictions from the known score. Oracle uses the observed target only for retrospective comparison.
* For budgets 5, 10, 15, 20, 30 and 50 percent, use `budget_to_k` from `src/budget_metrics.py` for every strategy, including S0. Round down within each outer test fold, with at least one segment. At 10% of 955 segments, select 95. Sort descending, then ascending sequence_id. S0 averages selection over 1,000 independent random permutations per outer test fold. Average metrics across permutations, never rank the mean rank. Recall is undefined with no positives.
* Use AP for PR-AUC. Single-class AP and constant-score Spearman are undefined. Use 2,000 paired source-group bootstrap draws with seed 42 and percentile 95% intervals. Preserve repeated observations together. Use held-out Logistic probability of D_high for Brier and reliability plots. No test-set recalibration.

## S1 and S2 for the budget comparison, 17 December 2026

For each repeat and outer fold compute the median of the observed `doctoravg` values over that fold's training segments only. Use the same [15 training centers](../results/2026-12-16/alperen-stage7-report/s1_centers.csv) for A and all B rotations because they share the partitions. For each held-out segment, S1 is `-abs(predicted_doctoravg - training_median)`. The ensemble mean closest to the training median ranks first. S2 is the sample variance of the five predictions (ddof 1), ranked highest first.

In A each ensemble member uses only signals. In B each member receives the signals and the one known score for the named reader. All three scores contribute to the training target doctoravg. The other two observed test scores and the observed test average are excluded from both strategies. The known score is already in each model input and receives no further weighting after prediction.

The center changed from 50 to a range of 74.000–74.233 before formal comparisons. We retained the original fits, S2, fold labels and Table 2. To rebuild the derived files from frozen predictions, run `python -m src.refresh_s1 --output .venv/s1-review` with a fresh destination. Use each rotation's `budget_inputs.csv.gz` under `alperen-stage7-report` for the comparison. The training manifest describes the original model fits.

## Reproduce the handoff

Run `python -m src.stage7_report --turn4 --output .venv/turn4-review` from the repository root in the project environment with a fresh destination. This rebuilds [Table 2](../results/2026-12-16/alperen-stage7-report/table2.md), coverage, strategy inputs, probabilities and calibration for all rotations using tracked predictions. Use `--turn3` instead for A alone. Neither option requires local model checkpoints. The full command without a turn flag also regenerates TreeSHAP plots from local fits.

The 17 December handoff uses the tracked submissions under `results/2026-12-16/`. The A models come from `ceyda-rf-scenario-a`, `ceyda-cnn-scenario-a` and `mine-linear-models`. For each B reader the report loads `mine-scenario-b/B-doctorN`, `ceyda-rf-scenario-b-doctorN` and `ceyda-cnn-scenario-b-doctorN`. It checks these against the same test keys as `alperen-stage7`. Missing tracked submissions stop the run. The former local linear check directory is no longer used.

The A and B S0 weights were regenerated after correcting the earlier upward rounding. The correction preserves the original permutations, all model predictions and Table 2.

Use the project Python 3.11 environment from the repository root. The commands below assume fresh output directories. The default full run uses four concurrent rotations, two XGBoost threads per fit and the existing grouped splits. Use the same thread count when reproducing results.

```powershell
.\.venv\Scripts\python.exe -m src.stage7_xgb --full --jobs 4 --threads 2 --output .venv/stage7-refit
.\.venv\Scripts\python.exe -m src.stage7_report --run .venv/stage7-refit --output .venv/stage7-review
```

For a smoke test use `python -m src.stage7_xgb --pilot` (repeat 1, fold 1 in each rotation). The report rejects pilot and unfinished training runs. Use `--output` to direct a fresh training run elsewhere and pass that directory to the report with `--run`. Saved per-fold models and intermediate CSV files are local. Refit to regenerate the TreeSHAP plots from scratch.

## Team handoff

The common runner accepts the named reader, D_B target and grouped split metadata. For any B adapter, call `rotation(signals, indexed_targets, reader)` from `src.stage7_xgb` with sequence-indexed data. It returns the reviewed inputs plus the first score, the target column name, and a check vector for validating the target. Keep the check vector outside model code. Pass only inputs and the training slice of the target to each fit. Use the shared runner with scenario B, the same reader, and the returned target name.

The report accepts `--team DIR --output NEW_DIR`. Put complete predictions.csv.gz files under DIR/A, DIR/B-doctor1, DIR/B-doctor2, DIR/B-doctor3 with distinct filenames per submission. Each file must contain one rotation, the shared schema and one or more of RF, CNN, Ridge, Ridge_Raters and Logistic. Logistic uses D_high as target and y_true, with positive-class probability in probability and y_score. Ridge_Raters supplies predicted_doctor1 through predicted_doctor3 in A, or the two unknown heads in B. Each delivered model must cover all 11,103 held-out rows exactly once and match reader-specific labels, keys and seeds. Run the report into a fresh directory when any team delivery arrives.

The default report uses official submissions in both scenarios. Files supplied with `--team` override the corresponding predictions for exploratory checks. Use the default inputs to reproduce the checked tables.

## Reading the files

* In alperen-stage7, run.json records the input digests, configuration, software versions and training commit. Each rotation has fold_metrics.csv and predictions.csv.gz. Columns mean_seed_0 through mean_seed_4 use the seeds in ensemble_seeds in order. Timings are in seconds.
* In alperen-stage7-report, each rotation has the checked Table 2 rows, fold scores, TreeSHAP plots and budget_inputs.csv.gz. S0_p10, for example, is a segment's fraction of selections at 10% over 1,000 permutations. Sum these weights over positives to obtain the expected hit count. Other ranks start at 1. The oracle column is reference-only. S5_source and probability source identify integration checks.
* Each bootstrap draw samples 1,357 source groups with replacement, preserving repeat and fold assignments. Weighted midranks include ties after replication. All 15 folds must be defined per draw and 95% of draws must be valid for an interval. B reader averages use the same group multiplicities. Calibration plots pool held-out predictions into ten fixed-width bins. The fold-level Brier file supports equal-fold averaging.
* The original feasibility run used four threads per XGBoost fit. With identical inputs and seed 42, repeating the first fold with four threads recovered the M1 choice (rate 0.03, depth 5, 500 trees), while two threads recovered the Stage 7 choice (rate 0.1, depth 3, 499 trees). These runs share a model family and should not be counted as independent evidence.
