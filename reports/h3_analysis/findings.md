# H3: FHR Missingness, Expert Disagreement,
and Prediction Error

**Author:** Ceyda

**Project:** CTG Disagreement Triage

**Analysis stage:** Turn 6

**Status:** Exploratory analysis; technically validated.

## 1. Research objective

This analysis investigates whether raw fetal heart rate
(FHR) missingness is associated with expert disagreement
and the prediction error of disagreement models.

The objective is to characterize these relationships,
rather than establish causality or clinical validity.

## 2. Dataset and experimental coverage

The dataset contains 3,701 CTG segments belonging to
1,357 source-record groups.

Each segment contains 1,024 samples per signal channel.

The analysis uses the official repeated group-aware
cross-validation predictions, with three repetitions
and five outer folds per repetition.

Five regression models were included:

- Random Forest (RF)
- Convolutional Neural Network (CNN)
- XGBoost
- Ridge regression
- Ridge_Raters

Scenario A and the three Scenario B reader rotations
were evaluated separately, producing 20 model
experiments and 222,060 held-out predictions.

The Logistic classifier was excluded because its
binary prediction target is not directly comparable
with continuous disagreement prediction errors.

No model was retrained for this analysis.

## 3. Missingness stratification

Raw FHR missingness was used before interpolation.

The full-dataset descriptive analysis used empirical
tertile thresholds:

| Group | Missingness definition | Segments |
|---|---|---:|
| Low | At most 23/1024 | 1264 |
| Medium | Above 23/1024 and at most 61/1024 | 1221 |
| High | Above 61/1024 | 1216 |

The thresholds correspond to approximately 2.25%
and 5.96% missingness.

These full-dataset thresholds are descriptive and
are not used for model training.

A sensitivity analysis independently fitted the
missingness thresholds using only the outer-training
partition of each fold.

## 4. Statistical methodology

Expert disagreement was evaluated using the official
D_SD target in Scenario A and the corresponding
D_B target in each Scenario B reader rotation.

For prediction errors, absolute held-out errors were
aggregated across the three repetitions.

The descriptive analysis assigns equal weight to
each segment. The train-only sensitivity analysis
preserves held-out prediction weights when a
segment changes missingness strata across repetitions.

Kruskal-Wallis tests, epsilon-squared effect sizes
and Spearman correlations were used for descriptive
statistical analysis.

Benjamini-Hochberg adjustment was applied within
the defined hypothesis families.

Because segments from the same source record may
be dependent, conventional rank-test p-values
should be interpreted cautiously.

Source-group bootstrap intervals were calculated
using 2,000 repetitions, seed 42, and pointwise
95% percentile confidence intervals.

The main reported contrast is the High-group mean
minus the Low-group mean.

The bootstrap preserves source-group dependence
and uses fixed predictions and fixed thresholds.
It does not include model retraining uncertainty.

## 5. Expert disagreement results

All four expert-disagreement contrasts were positive,
with confidence intervals entirely above zero.

This indicates a consistent positive association
between FHR missingness and expert disagreement
in the evaluated dataset.

| Rotation | Target | High-Low | 95% CI |
|---|---|---:|---|
| A | D_SD | 4.3126 | [4.0806, 4.5533] |
| B-doctor1 | D_B_doctor1 | 4.3128 | [4.0809, 4.5526] |
| B-doctor2 | D_B_doctor2 | 6.0220 | [5.6754, 6.3719] |
| B-doctor3 | D_B_doctor3 | 6.9163 | [6.5570, 7.2856] |

For Scenario A, the descriptive mean disagreement
increased from approximately 10.07 in the Low group
to 12.52 in the Medium group and 14.38 in the High
group.

The corresponding Spearman correlation was
approximately 0.654, indicating a positive monotonic
association.

These findings describe expert disagreement and
must not be interpreted as evidence of fetal
compromise or clinical outcomes.

## 6. Model prediction error results

The relationship between missingness and model
prediction error differed from the relationship
between missingness and true expert disagreement.

Of the 20 descriptive model-error contrasts:

- 17 had confidence intervals entirely below zero.
- 3 had confidence intervals including zero.
- None had confidence intervals entirely above zero.

| Rotation | Model | High-Low MAE | 95% CI | Direction |
|---|---|---:|---|---|
| A | RF | -0.0782 | [-0.1237, -0.0326] | Negative |
| A | CNN | -1.0907 | [-1.2140, -0.9716] | Negative |
| A | XGBoost | 0.0043 | [-0.0285, 0.0365] | Includes zero |
| A | Ridge | -0.3323 | [-0.4007, -0.2642] | Negative |
| A | Ridge_Raters | -0.3293 | [-0.3983, -0.2610] | Negative |
| B-doctor1 | RF | -0.0985 | [-0.1427, -0.0535] | Negative |
| B-doctor1 | CNN | -0.9938 | [-1.1156, -0.8729] | Negative |
| B-doctor1 | XGBoost | -0.0185 | [-0.0517, 0.0150] | Includes zero |
| B-doctor1 | Ridge | -0.3764 | [-0.4454, -0.3082] | Negative |
| B-doctor1 | Ridge_Raters | -0.3836 | [-0.4526, -0.3152] | Negative |
| B-doctor2 | RF | -0.0982 | [-0.1575, -0.0391] | Negative |
| B-doctor2 | CNN | -0.7752 | [-0.9092, -0.6500] | Negative |
| B-doctor2 | XGBoost | -0.0223 | [-0.0655, 0.0220] | Includes zero |
| B-doctor2 | Ridge | -0.1590 | [-0.2517, -0.0682] | Negative |
| B-doctor2 | Ridge_Raters | -0.1574 | [-0.2503, -0.0665] | Negative |
| B-doctor3 | RF | -0.2767 | [-0.3382, -0.2137] | Negative |
| B-doctor3 | CNN | -1.9206 | [-2.1274, -1.7170] | Negative |
| B-doctor3 | XGBoost | -0.1172 | [-0.1637, -0.0720] | Negative |
| B-doctor3 | Ridge | -0.8899 | [-0.9883, -0.7982] | Negative |
| B-doctor3 | Ridge_Raters | -0.9089 | [-1.0087, -0.8171] | Negative |

The three uncertain contrasts were XGBoost in
Scenario A, Scenario B doctor1, and Scenario B
doctor2.

A confidence interval including zero does not
establish equivalence or absence of an association.

The results do not support a general claim that
higher FHR missingness necessarily produces higher
prediction error.

One possible explanation is that missingness carries
information associated with the disagreement target.
Other explanations include differences in target
distributions, case composition, and model behavior.

These explanations remain hypotheses and were
not established by the current analysis.

## 7. Train-only sensitivity analysis

Missingness thresholds were fitted separately
within each outer-training partition.

The sensitivity analysis reproduced the same
confidence-interval classification across all
20 model experiments.

The direction of the point estimates was also
preserved in all 20 experiments.

| Rotation | Model | Train-only High-Low MAE | 95% CI | Direction |
|---|---|---:|---|---|
| A | RF | -0.0794 | [-0.1251, -0.0335] | Negative |
| A | CNN | -1.1054 | [-1.2300, -0.9843] | Negative |
| A | XGBoost | 0.0033 | [-0.0297, 0.0358] | Includes zero |
| A | Ridge | -0.3367 | [-0.4048, -0.2687] | Negative |
| A | Ridge_Raters | -0.3338 | [-0.4030, -0.2644] | Negative |
| B-doctor1 | RF | -0.1011 | [-0.1454, -0.0559] | Negative |
| B-doctor1 | CNN | -1.0056 | [-1.1284, -0.8840] | Negative |
| B-doctor1 | XGBoost | -0.0197 | [-0.0529, 0.0136] | Includes zero |
| B-doctor1 | Ridge | -0.3810 | [-0.4508, -0.3122] | Negative |
| B-doctor1 | Ridge_Raters | -0.3882 | [-0.4578, -0.3193] | Negative |
| B-doctor2 | RF | -0.1010 | [-0.1606, -0.0419] | Negative |
| B-doctor2 | CNN | -0.7864 | [-0.9202, -0.6616] | Negative |
| B-doctor2 | XGBoost | -0.0234 | [-0.0663, 0.0211] | Includes zero |
| B-doctor2 | Ridge | -0.1632 | [-0.2550, -0.0735] | Negative |
| B-doctor2 | Ridge_Raters | -0.1615 | [-0.2539, -0.0708] | Negative |
| B-doctor3 | RF | -0.2817 | [-0.3424, -0.2181] | Negative |
| B-doctor3 | CNN | -1.9367 | [-2.1465, -1.7311] | Negative |
| B-doctor3 | XGBoost | -0.1191 | [-0.1655, -0.0744] | Negative |
| B-doctor3 | Ridge | -0.8962 | [-0.9970, -0.8033] | Negative |
| B-doctor3 | Ridge_Raters | -0.9154 | [-1.0166, -0.8244] | Negative |

This supports robustness to the evaluated
missingness-threshold definitions, but does not
establish robustness to every possible definition
or to external datasets.

## 8. Publication figures

- [Figure A: Expert disagreement](h3_figure_a_disagreement.pdf)
- [Figure B: Scenario A errors](h3_figure_b_scenario_a_errors.pdf)
- [Figure C: Scenario B errors](h3_figure_c_scenario_b_errors.pdf)
- [Figure D: High-Low contrasts](h3_figure_d_error_contrasts.pdf)
- [Figure E: Sensitivity analysis](h3_figure_e_sensitivity.pdf)

Figures A-D display pointwise bootstrap confidence
intervals.

Figure A uses panel-specific vertical-axis scales.
Figure C uses a shared vertical-axis range of 0-4.

Figure E displays point estimates only; its
confidence intervals are available in the
corresponding results tables.

Both PNG and PDF versions are provided.

## 9. Publication tables

- [Expert disagreement intervals](h3_disagreement_intervals.csv)
- [Model error intervals](h3_model_error_intervals.csv)
- [High-Low contrasts](h3_high_low_contrasts.csv)
- [Sensitivity comparison](h3_sensitivity_comparison.csv)

Additional supporting files include segment-level
error tables, statistical tests, bootstrap summaries
and bootstrap distributions.

## 10. Reproducibility and validation

The analysis was independently checked against
the saved predictions and bootstrap results.

Validation coverage included:

- 264 point estimates.
- 264 confidence intervals.
- 264,000 paired bootstrap contrast values.
- Four publication tables.
- 528,000 reproduced bootstrap estimates.
- 44 reproduced High-Low contrasts.
- 20 reproduced sensitivity comparisons.
- 71 automated H3 tests.

The bootstrap computation was rerun using the
permanent analysis code and reproduced the
validated numerical results within the configured
tolerance.

Permanent implementation files:

- `src/h3_analysis.py`
- `src/run_h3_analysis.py`
- `src/run_h3_bootstrap.py`
- `src/h3_figures.py`
- `tests/test_h3_analysis.py`
- `tests/test_h3_delivery.py`

The permanent figure generator was validated
against the publication tables.

PNG figures were visually reviewed. PDF files
were checked for file-format integrity, but a
separate PDF page-level visual review was not
performed.

## 11. Limitations

- The analysis is observational and exploratory.
- The dataset is limited to the available expert
  annotations and source-record groups.
- Source-record groups should not automatically
  be interpreted as verified patient identifiers.
- Conventional rank tests do not fully account
  for within-source dependence.
- Bootstrap intervals are pointwise, not
  simultaneous confidence intervals.
- Bootstrap resampling conditions on the fitted
  models and missingness thresholds.
- Different target distributions across strata
  may affect absolute prediction error.
- The analysis does not establish a causal effect
  of missingness on disagreement or prediction error.
- External validation and clinical expert review
  have not been performed.
- The final analysis protocol and hypothesis
  families remain subject to team approval.

## 12. Conclusion

Higher raw FHR missingness was consistently
associated with greater expert disagreement.

However, higher missingness did not consistently
correspond to higher disagreement prediction error.

Most evaluated model experiments instead showed
lower mean absolute error in the High-missingness
group, with three uncertain contrasts.

These findings were preserved under outer-training-only
missingness stratification.

The results demonstrate the importance of separating
signal-quality associations with expert disagreement
from signal-quality associations with model error.

They should be interpreted as exploratory,
dataset-specific findings rather than clinical
or causal conclusions.
