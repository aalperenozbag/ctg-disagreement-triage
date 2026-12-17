
# Exploratory Statistical Analysis and Expert Agreement

**Project:** CTG Disagreement Triage | **Contributor:** Amine Açar (mine)

## Work completed

| Date | Stage | Contribution |
|---|---|---|
| 6 Dec | 0 | Literature review and novelty assessment (`docs/mine/literature-review/`). |
| 7–8 Dec | 2 | Score EDA, Friedman, Holm-adjusted Wilcoxon, Pearson/Spearman and Bland–Altman. |
| 9–10 Dec | 3–4 | Fixed targets and training-only target validation on shared folds. |
| 11 Dec | 2 | ICC, interval Krippendorff alpha, group-bootstrap intervals and LOWESS. |
| 12 Dec | 2, 11 | Table 1, Figure 2 and manuscript introduction drafts prepared separately. |

## Main findings

- **Data:** 3,701 segments, 1,357 source groups, three raters and 1,024 samples per channel. No missing/non-finite scores or duplicate segment IDs; all provided `doctoravg` values matched the calculated means. No rows removed. The original benchmark has 278 groups spanning splits (20.49%).
- **Scores:** Doctor 1, 2 and 3 means (SD): 74.008 (5.231), 61.632 (6.282), 86.190 (6.813). All segments satisfy doctor2 < doctor1 < doctor3. Friedman and all Holm-adjusted Wilcoxon tests gave p < 0.001 at both levels. Kendall's W = 1 indicates consistent ordering, not perfect agreement. Segment Pearson r = 0.575–0.905; Spearman rho = 0.697–0.929. Doctor 2–3 had the widest Bland–Altman limits (−36.429, −12.686; bias ± 1.96 SD).
- **Targets:** `D_SD` (sample SD, ddof=1) averaged 12.293 (SD 3.028); `D_range` (max−min) averaged 24.557. `D_B` is the mean absolute difference from the selected first reader, calculated for all three doctors. `doctoravg` is a reference, not a Scenario A input.

| Absolute agreement | Segment estimate [95% CI] | Source-group mean estimate [95% CI] |
|---|---|---|
| ICC(2,1) | 0.150 [0.141, 0.159] | 0.155 [0.141, 0.170] |
| ICC(2,k), k=3 | 0.346 [0.330, 0.362] | 0.356 [0.330, 0.380] |
| Interval alpha | −0.159 [−0.176, −0.141] | −0.143 [−0.169, −0.116] |

Absolute agreement is low despite positive correlations. Intervals use 2,000 source-group bootstrap draws per level (seed 42). LOWESS (frac=0.30, it=0, 200 points) rises near scores 62–79 and then falls; sparse low-score data preclude a simple inverted-U conclusion.

## Validation and integration

- Shared folds: 3 repeats (seeds 42–44), 5 outer and 3 inner folds; 55,515 assignments. All 60 partition checks passed with zero group overlap. `D_high` uses the training 80th percentile (outer thresholds 14.752–14.825); `D_adj` subtracts training-only mean rater deviations before recalculating SD. Held-out mean disagreement decreased from 12.293 to 2.437 (80.17%, weighted across 11,103 evaluation assignments, not independent segments). Neither target is stored globally.
- All 23 local unit tests and six library reference checks passed. Blockwise Krippendorff validation resolved the memory error without changing estimates. CSV and PNG checks passed; Ceyda's preliminary target formulas match ours.
- **Outputs:** `results/stage-2/` (8 CSV), `figures/stage-2/` (15 PNG), `results/targets.csv`, `results/stage-3/fold_target_validation.csv`. Reproduce using `eda_scores.py`, `agreement_analysis.py`, `targets.py`, `validate_fold_targets.py --folds PATH` and `reliability_analysis.py` under `src/`.

## Pending work

Final feature-table alignment, signal-only feature provenance, shared loader, environment and license review require team confirmation. Scenario A excludes scores, targets and identifiers from predictors. Stage 6 feasibility and the full H4 predictive comparison remain pending. Source groups are not confirmed patient IDs; clinical accuracy or outcome improvement has not been demonstrated.
