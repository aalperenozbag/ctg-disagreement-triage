# Scenario A feasibility on 15 December 2026

## Input and fold checks

The run uses the workbook and target table from `main` commit `61f0132`, the shared fold file, and the exact feature table from Ceyda's commit `7b96e7fe94c06cf7bae9b2e60512912094ca37d5`. The feature table is pinned because Ceyda's branch is pending review. The manifest records the input checksums.

The workbook check confirmed 3,701 segment IDs, 1,357 source recording groups, and 1,024 samples per channel in every segment. Targets and features matched the same 3,701 sequence IDs. The shared fold and target validators passed 15 outer and 45 inner partition checks with zero group overlap. The feature table contains 90 signal columns. The input selector uses the names in `config/feasibility.json`. `sequence_id` is the row index used for alignment and output, while group IDs remain part of the fold and prediction records. The extractor exports the five doctor-derived disagreement fields separately from the signal table. K1 uses the 15 quality columns from the config.

## Run the comparison

After fetching Ceyda's branch, extract the pinned feature table into the ignored `data/processed/` directory and run from the repository root. The workbook, shared folds, and Mine's targets are available from `main`.

```powershell
git fetch origin ceyda
.\.venv\Scripts\python.exe -c "from pathlib import Path; from subprocess import check_output; Path('data/processed/ceyda-latest-features.csv').write_bytes(check_output(['git', 'show', '7b96e7fe94c06cf7bae9b2e60512912094ca37d5:data/processed/features.csv']))"
.\.venv\Scripts\python.exe src/feasibility.py --features data/processed/ceyda-latest-features.csv --check-only
.\.venv\Scripts\python.exe src/feasibility.py --features data/processed/ceyda-latest-features.csv --feature-commit 7b96e7fe94c06cf7bae9b2e60512912094ca37d5 --threads 4
```

K0 predicts the outer training target mean. K1 and M1 use XGBoost's native missing-value handling. For this preliminary run they use learning rate 0.1 and depth 3. Each inner validation fold determines an early-stopping round. The final fit uses the median of the three rounds and the full outer training partition. The `--tune` option evaluates the full configured grid on inner MAE and saves its selected settings per outer fold. Use a separate `--output` path to retain this run.

K2 fits fixed 100-tree mean-score XGBoost models to produce strictly held-out inner predictions. A quadratic fit maps those predictions to training `D_SD`. The corresponding outer mean-score fit provides the K2 inputs at test time. K3 fits a quadratic to the actual mean scores as the descriptive oracle. Only the K3 reference uses actual test mean scores. The 80th-percentile `D_SD` cutoff is learned from each outer training partition and labels tied scores as high disagreement.

The prediction key is `scenario`, `reader`, `repeat`, `outer_fold`, `model`, `sequence_id`, and `source_record_group`. Scenario A has an empty reader. The prediction file includes `y_true`, `y_pred`, `D_high`, and `y_score`. The ranking score is the predicted disagreement, and K2 also exports its predicted mean score. Fold metrics include elapsed seconds, seed, and model settings.

## Preliminary comparison

The table reports the means of 15 outer-fold metrics. The CSV also contains standard deviations and valid fold counts. PR-AUC is implemented as average precision (AP) for this run. Constant scores have undefined Spearman correlation. AP is blank for single-class folds.

| Model | MAE | RMSE | Spearman | AP |
| --- | ---: | ---: | ---: | ---: |
| K0 | 2.335 | 3.035 | — | 0.199 |
| K1 | 1.460 | 1.903 | 0.740 | 0.709 |
| K2 | 2.084 | 2.904 | 0.356 | 0.200 |
| K3 · oracle | 2.125 | 2.924 | 0.366 | 0.189 |
| M1 | 0.475 | 0.639 | 0.974 | 0.949 |

M1 had a lower mean MAE and higher mean AP than K2. The 55,515 matched predictions and 75 fold-metric rows support the paired group-bootstrap handoff. The team still needs to confirm the metric convention, review the feature changes and intervals, and record the supervisor's decision before the official broader experiments. The three-computer loader check also remains open.
