# Turn 5 — Final Budget-Recall Evaluation

## 1. Deliverables

- Figure 3: Scenario A budget-recall curves.
- Scenario B: reader-mean budget-recall curves.
- PNG and PDF formats for both figures.
- Pointwise 95% source-group bootstrap confidence intervals.
- Reader-level results for all three Scenario B rotations.
- Relative improvement at the 10% review budget.
- Primary recall comparisons with Holm-adjusted p-values.

## 2. Evaluation protocol

The figures use the validated team handoff results.
The review budgets are 5%, 10%, 15%, 20%, 30%, and 50%.
All seven strategies (S0-S5 and Oracle) are included.

The inference results use 2,000 source-group bootstrap
draws with seed 42. Confidence intervals are pointwise,
rather than simultaneous confidence bands.

Scenario B is summarized using the mean across the three
reader rotations. Reader-specific results are retained
separately.

## 3. Random baseline

The original S0 point estimates use 1,000 random
permutations. The bootstrap confidence intervals describe
analytical random expectation.

The final figures therefore display analytical random
expectation for S0, matching the confidence-interval
estimand. The original permutation-based estimates remain
available in the accompanying CSV files.

Relative improvement point estimates use the original
permutation-based random baseline. Their bootstrap ratio
intervals refer to expected random review, as explicitly
identified in the source results.

## 4. Main findings at 10% review budget

| Scenario | Strategy | Recall (%) | 95% CI (%) |
|---|---|---:|---:|
| A | S0 expectation | 9.94 | 9.91-9.96 |
| A | S4 | 49.58 | 46.38-53.45 |
| A | S5 | 44.85 | 42.28-48.19 |
| A | Oracle | 50.11 | 47.01-54.52 |
| B reader mean | S0 expectation | 9.94 | 9.91-9.96 |
| B reader mean | S4 | 49.45 | 46.44-53.40 |
| B reader mean | S5 | 44.76 | 42.23-47.85 |
| B reader mean | Oracle | 49.73 | 46.70-54.05 |

At a 10% review budget, S4 retrieves approximately half
of the high-disagreement segments in both scenarios.

Relative to the original permutation-based S0 estimate:

- Scenario A S4: 4.97-fold recall, 397.35% relative increase.
- Scenario A S5: 4.50-fold recall, 349.86% relative increase.
- Scenario B S4: 4.96-fold recall, 396.31% relative increase.
- Scenario B S5: 4.49-fold recall, 349.15% relative increase.

## 5. Paired comparisons

The 48 primary recall comparisons evaluate S4 and S5
against S1 and S2 across six budgets in Scenario A and
Scenario B reader mean.

All 48 primary comparisons have positive observed
differences and Holm-adjusted p-values below 0.05 under
the supplied inference protocol.

These comparisons do not establish equivalence to Oracle
or superiority of S4 over S5.

## 6. Independent validation

The independent statistical validation reproduced:

- 630 point estimates.
- 630 confidence intervals.
- 630 Alperen-Mine point-estimate agreements.
- 360 paired differences.
- 360 paired confidence intervals.
- 360 raw p-values.
- 360 Holm-adjusted p-values across 15 families.
- 180 relative improvement records.

The validation used the saved bootstrap draws rather
than independently regenerating them from raw inputs.

All six final source file checksums were verified.
All nine original output checksums were verified.

Reproduction with the permanent generator produced
exactly matching values in four CSV tables and pixel-level
identical PNG figures in the local environment.

Both PNG and PDF figures passed visual inspection.

## 7. Reproduction

Run from the repository root using the project Python
3.11.18 environment:

    python -m src.turn5_final_figures \
        --output reports/turn5_budget_reproduced

Use a new output directory. The generator refuses to
overwrite an existing directory.

The original final figures were generated before the
permanent module was saved. Their equivalence to the
permanent module was verified by reproduction.

PDF metadata can differ between independent runs.

## 8. Limitations

The final visualization reuses existing model predictions
and bootstrap results. No model retraining or bootstrap
resampling was performed during figure generation.

Mine's inference manifest records Python 3.12.10.
The independent numerical validation and visualization
were performed with Python 3.11.18.

Existing matmul RuntimeWarnings in Alperen's table module
remain unresolved. Independent point-estimate validation
found no numerical discrepancy in the published results.

The findings describe disagreement-prioritization
performance on the research dataset. They do not establish
clinical effectiveness, diagnostic validity, or external
generalizability.
