# Turn 5 — Preliminary Budget–Recall Findings

## 1. Status

These are independently validated descriptive results.
Confidence intervals and Holm-adjusted comparisons
are pending team statistical outputs.

No new model training was performed.

## 2. Scenario A and Scenario B

### A

| Budget (%) | S0 recall (%) | S4 recall (%) | S5 recall (%) | Oracle recall (%) |
|---:|---:|---:|---:|---:|
| 5 | 4.95 | 24.68 | 23.38 | 24.87 |
| 10 | 9.97 | 49.58 | 44.85 | 50.11 |
| 15 | 14.97 | 71.61 | 63.62 | 75.26 |
| 20 | 19.97 | 87.00 | 76.84 | 97.59 |
| 30 | 29.96 | 98.45 | 92.14 | 100.00 |
| 50 | 49.97 | 100.00 | 98.71 | 100.00 |

### B-mean

| Budget (%) | S0 recall (%) | S4 recall (%) | S5 recall (%) | Oracle recall (%) |
|---:|---:|---:|---:|---:|
| 5 | 4.95 | 24.67 | 23.18 | 24.69 |
| 10 | 9.96 | 49.45 | 44.76 | 49.73 |
| 15 | 14.96 | 72.48 | 63.76 | 74.69 |
| 20 | 19.97 | 89.64 | 78.15 | 96.90 |
| 30 | 29.97 | 98.92 | 91.57 | 100.00 |
| 50 | 49.97 | 100.00 | 98.43 | 100.00 |

## 3. Relative improvement at 10% budget

| Rotation | Strategy | Recall (%) | Random (%) | Gain (pp) | Recall ratio | Relative gain (%) |
|---|---|---:|---:|---:|---:|---:|
| A | S4 | 49.58 | 9.97 | 39.61 | 4.9735 | 397.35 |
| A | S5 | 44.85 | 9.97 | 34.88 | 4.4986 | 349.86 |
| B-mean | S4 | 49.45 | 9.96 | 39.49 | 4.9631 | 396.31 |
| B-mean | S5 | 44.76 | 9.96 | 34.79 | 4.4915 | 349.15 |
| doctor1 | S4 | 49.33 | 9.97 | 39.36 | 4.9491 | 394.91 |
| doctor1 | S5 | 44.49 | 9.97 | 34.52 | 4.4639 | 346.39 |
| doctor2 | S4 | 49.12 | 9.96 | 39.16 | 4.9339 | 393.39 |
| doctor2 | S5 | 40.84 | 9.96 | 30.89 | 4.1027 | 310.27 |
| doctor3 | S4 | 49.92 | 9.97 | 39.95 | 5.0063 | 400.63 |
| doctor3 | S5 | 48.93 | 9.97 | 38.96 | 4.9073 | 390.73 |

## 4. Descriptive interpretation

S4 achieves the highest observed recall among
deployable strategies at all evaluated budgets
in Scenario A and the Scenario B reader mean.

S5 is the second-highest deployable strategy
in these aggregated descriptive comparisons.

S3 consistently exceeds random selection.

S1 remains below random selection in both
aggregated scenarios.

S2 remains below random selection in Scenario A
but exceeds it at the 30% and 50% budgets
in the Scenario B reader mean.

These observations do not establish statistical
significance or clinical effectiveness.

## 5. Validation

- Independent fold metrics: 2,520/2,520 matched.
- Independent point estimates: 210/210 matched.
- Targeted unit tests: 29/29 passed.
- Original preview checksums: 8/8 passed.
- Both preliminary figures visually reviewed.

## 6. Pending work

Integrate verified source-group bootstrap intervals
and paired Holm-adjusted comparisons.

Regenerate and validate the final figures.

Do not treat preliminary point estimates as
confirmed statistical superiority.
