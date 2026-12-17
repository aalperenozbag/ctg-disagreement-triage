# Research Overview and Key Findings

**Reporting period:** 14–18 December 2026  
**Status as of:** 17 December 2026  
**Primary budget repository reference:** [`4b992a6`](https://github.com/aalperenozbag/ctg-disagreement-triage/commit/4b992a631bfce7767a4b83fe80f01635fa9a17bc)

## Research objective

Predict expert disagreement in CTG recordings and evaluate second-opinion review prioritization. Scenario A uses signals only; Scenario B adds the known first-reader score. This work concerns disagreement and review workflow, not fetal diagnosis.

## Scientific reports — reading order

| Report | Scope | Status |
| --- | --- | --- |
| [Experimental and statistical methodology](statistical-methodology.md) | Shared targets, grouped validation, metrics and bootstrap protocol | Complete |
| [Feasibility and control-model comparison](feasibility-analysis.md) | K0–K3/M1, paired comparison and H1 | Complete |
| [Scenario A — model evaluation](scenario-a-evaluation.md) | Signal-only model results and confidence intervals | Complete |
| [Scenario B — model evaluation](scenario-b-evaluation.md) | Three first-reader rotations, reader means and calibration metric | Complete |
| [Budget-based review prioritization](budget-analysis.md) | S0–S5 and oracle, budget metrics, bootstrap, Holm and H2 | Complete; final figure/table check pending |
| [Systematic reader bias](bias-correction-h4.md) | H4 bias correction and residual target | Complete |
| [Sensitivity to disagreement definitions](sensitivity-analysis.md) | D_range and upper 10%/30% definitions | Complete |
| [Integrated statistical review](integrated-statistical-review.md) | Verification, CNN reproducibility, limitations and remaining reporting | Individual review complete; team reconciliation pending |

## Key findings

- **Feasibility:** direct XGBoost (M1) improves MAE by 77.94% over K2 and AP by 0.751480; both paired 95% intervals exclude zero. H1 is supported within the evaluated dataset.
- **Model performance:** tree-based models give the strongest observed predictive performance. Among Mine's models, Logistic has the highest AP in both scenarios.
- **Budgeted review:** at 10% capacity, S4 captures 49.58% of high-disagreement segments in A and 49.45% in the B reader mean, compared with 9.97% and 9.96% under simulated random selection. Paired comparisons and practical gains support H2; the full evidence is in the budget report.
- **Reader bias:** mean outer-evaluation disagreement decreases by 80.11% after training-only bias correction. Residual prediction remains strong (AP 0.932811), but performance decreases; H4 is partially supported.
- **Sensitivity:** H1 is supported for D_SD and D_range across upper 10%, 20% and 30% definitions. H2 retains positive differences for all 936 exploratory contrasts, with family-specific Holm correction.

## Remaining work

Reconcile the final Table 3 and Figure 3 with the merged budget results; integrate the team's additional analyses and prepare the IMRaD manuscript with TRIPOD+AI documentation. Detailed metrics, result links and limitations are maintained in the topical reports above rather than duplicated here.
