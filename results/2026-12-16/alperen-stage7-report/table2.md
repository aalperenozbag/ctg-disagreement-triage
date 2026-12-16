# Table 2. Outer-test model comparison

Each cell gives the mean ± sample SD across 15 outer folds followed by the 95% source-group bootstrap interval for the mean. The B average first averages all three readers within each fold and within each paired bootstrap draw.

K3 is a retrospective reference. M1 is the earlier four-thread feasibility run of the direct XGBoost family. The two-thread Stage 7 run supplies S4. Logistic predicts a binary event. A dash marks an inapplicable or undefined metric.

Scenario A includes the submitted RF, CNN and linear predictions. B rows marked integration_check are independent verification runs. See [coverage](coverage.csv) for outstanding team deliveries.

## A

| Model | Source | MAE | RMSE | Spearman | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | stage7 | 0.461 ± 0.019 [0.448, 0.475] | 0.636 ± 0.034 [0.609, 0.663] | 0.974 ± 0.003 [0.971, 0.977] | 0.950 ± 0.010 [0.939, 0.960] |
| K0 | full_grid | 2.335 ± 0.086 [2.264, 2.427] | 3.035 ± 0.098 [2.948, 3.138] | — | 0.199 ± 0.014 [0.184, 0.213] |
| K1 | full_grid | 1.459 ± 0.061 [1.419, 1.506] | 1.901 ± 0.081 [1.847, 1.966] | 0.741 ± 0.024 [0.723, 0.760] | 0.711 ± 0.030 [0.680, 0.749] |
| K2 | full_grid | 2.084 ± 0.083 [2.014, 2.175] | 2.904 ± 0.097 [2.808, 3.021] | 0.356 ± 0.035 [0.324, 0.386] | 0.200 ± 0.022 [0.187, 0.220] |
| K3 | full_grid | 2.125 ± 0.077 [2.054, 2.214] | 2.924 ± 0.113 [2.823, 3.040] | 0.366 ± 0.034 [0.332, 0.400] | 0.189 ± 0.020 [0.176, 0.210] |
| M1 | full_grid | 0.460 ± 0.020 [0.447, 0.475] | 0.637 ± 0.035 [0.607, 0.666] | 0.974 ± 0.003 [0.971, 0.977] | 0.951 ± 0.009 [0.939, 0.961] |
| RF | team | 0.587 ± 0.030 [0.568, 0.608] | 0.832 ± 0.050 [0.796, 0.866] | 0.958 ± 0.006 [0.953, 0.962] | 0.929 ± 0.014 [0.914, 0.942] |
| CNN | team | 1.508 ± 0.117 [1.460, 1.574] | 2.088 ± 0.149 [2.018, 2.173] | 0.841 ± 0.026 [0.831, 0.850] | 0.805 ± 0.033 [0.778, 0.833] |
| Logistic | team | — | — | — | 0.864 ± 0.024 [0.841, 0.890] |
| Ridge | team | 1.048 ± 0.031 [1.018, 1.082] | 1.359 ± 0.050 [1.315, 1.403] | 0.885 ± 0.014 [0.875, 0.896] | 0.837 ± 0.029 [0.812, 0.865] |
| Ridge_Raters | team | 1.049 ± 0.030 [1.020, 1.082] | 1.359 ± 0.048 [1.316, 1.404] | 0.885 ± 0.013 [0.875, 0.896] | 0.835 ± 0.028 [0.810, 0.864] |

## B-reader-mean

| Model | Source | MAE | RMSE | Spearman | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | stage7 | 0.458 ± 0.022 [0.442, 0.475] | 0.696 ± 0.041 [0.658, 0.732] | 0.985 ± 0.002 [0.982, 0.986] | 0.967 ± 0.007 [0.960, 0.974] |
| Logistic | integration_check | — | — | — | 0.885 ± 0.023 [0.865, 0.905] |
| Ridge | integration_check | 1.284 ± 0.037 [1.249, 1.324] | 1.694 ± 0.058 [1.643, 1.746] | 0.893 ± 0.012 [0.884, 0.903] | 0.845 ± 0.023 [0.823, 0.868] |
| Ridge_Raters | integration_check | 1.283 ± 0.038 [1.249, 1.322] | 1.695 ± 0.059 [1.644, 1.747] | 0.894 ± 0.012 [0.884, 0.903] | 0.845 ± 0.023 [0.823, 0.868] |

## B-doctor1

| Model | Source | MAE | RMSE | Spearman | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | stage7 | 0.367 ± 0.016 [0.354, 0.381] | 0.551 ± 0.034 [0.521, 0.581] | 0.984 ± 0.002 [0.982, 0.985] | 0.964 ± 0.008 [0.954, 0.972] |
| Logistic | integration_check | — | — | — | 0.890 ± 0.025 [0.867, 0.913] |
| Ridge | integration_check | 1.044 ± 0.031 [1.014, 1.078] | 1.360 ± 0.051 [1.315, 1.405] | 0.888 ± 0.013 [0.878, 0.898] | 0.840 ± 0.029 [0.816, 0.868] |
| Ridge_Raters | integration_check | 1.043 ± 0.031 [1.013, 1.077] | 1.359 ± 0.051 [1.315, 1.405] | 0.889 ± 0.013 [0.879, 0.899] | 0.841 ± 0.029 [0.816, 0.868] |

## B-doctor2

| Model | Source | MAE | RMSE | Spearman | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | stage7 | 0.549 ± 0.030 [0.531, 0.568] | 0.790 ± 0.043 [0.752, 0.828] | 0.980 ± 0.003 [0.977, 0.982] | 0.954 ± 0.013 [0.943, 0.963] |
| Logistic | integration_check | — | — | — | 0.824 ± 0.034 [0.795, 0.852] |
| Ridge | integration_check | 1.458 ± 0.047 [1.418, 1.500] | 1.864 ± 0.061 [1.812, 1.916] | 0.861 ± 0.015 [0.848, 0.873] | 0.760 ± 0.029 [0.728, 0.793] |
| Ridge_Raters | integration_check | 1.457 ± 0.047 [1.418, 1.500] | 1.863 ± 0.061 [1.811, 1.916] | 0.860 ± 0.015 [0.848, 0.873] | 0.759 ± 0.029 [0.728, 0.793] |

## B-doctor3

| Model | Source | MAE | RMSE | Spearman | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| XGBoost | stage7 | 0.457 ± 0.021 [0.438, 0.479] | 0.745 ± 0.050 [0.694, 0.793] | 0.990 ± 0.002 [0.988, 0.991] | 0.984 ± 0.006 [0.978, 0.989] |
| Logistic | integration_check | — | — | — | 0.942 ± 0.015 [0.927, 0.955] |
| Ridge | integration_check | 1.349 ± 0.046 [1.305, 1.399] | 1.858 ± 0.074 [1.789, 1.931] | 0.932 ± 0.009 [0.925, 0.938] | 0.935 ± 0.019 [0.919, 0.949] |
| Ridge_Raters | integration_check | 1.348 ± 0.048 [1.303, 1.398] | 1.863 ± 0.077 [1.793, 1.936] | 0.932 ± 0.009 [0.925, 0.938] | 0.935 ± 0.019 [0.918, 0.949] |
