# Review-Selection Error Analysis: Scientific Findings

## 1. Objective

This analysis characterizes persistent review-selection
errors using existing held-out disagreement predictions.

The objective is to identify descriptive signal patterns
associated with missed-high and false-alarm examples,
rather than to establish clinical diagnostic conclusions.

## 2. Experimental configuration

| Parameter | Value |
|---|---|
| Model | Random Forest |
| Channel condition | Full |
| Scenario | A |
| Target | D_SD |
| Review budget | 20% |
| Cross-validation repeats | 3 |
| Outer folds per repeat | 5 |
| Total outer folds | 15 |
| Unique segments | 3,701 |
| Source record groups | 1,357 |
| Held-out prediction records | 11,103 |
| Model retraining | No |

The full-channel RF model and 20% review budget were
selected before inspecting the real error examples.

This configuration remains subject to academic approval.

## 3. Review-selection performance

The high-disagreement definition was inherited from the
official outer-training thresholds.

Selection was performed independently within each outer
test fold using the existing prediction scores.

| Metric | Result |
|---|---:|
| True-positive records | 1,873 |
| Missed-high records | 343 |
| False-alarm records | 343 |
| True-negative records | 8,544 |
| Mean fold Recall@20% | 0.847175 |
| Mean fold Precision@20% | 0.844570 |

These counts represent repeated held-out prediction
records rather than independent patients or unique
segments.

## 4. Deterministic example selection

The predefined repeat-aware selection protocol was used
without changing the ranking criteria after inspecting
the selected examples.

| Selection property | Result |
|---|---:|
| Missed-high examples | 20 |
| False-alarm examples | 20 |
| Unique selected segments | 40 |
| Unique source record groups | 39 |
| Cross-category segment overlap | 0 |
| Persistent errors across all three repeats | 40 |
| Repeat-specific detail records | 120 |

All selected examples exhibited their corresponding
error type in all three cross-validation repeats.

Within each category, all 20 examples belonged to
distinct source record groups.

One source record group was represented in both
categories by different segments.

Source record groups are not confirmed patient
identifiers.

## 5. Regression error characteristics

| Metric | Missed-high | False-alarm |
|---|---:|---:|
| Mean true disagreement | 16.2922 | 13.5945 |
| Mean predicted disagreement | 13.6546 | 15.1440 |
| Mean signed error | -2.6376 | 1.5495 |
| Mean segment MAE | 2.6376 | 1.5495 |

The selected missed-high examples exhibited systematic
underprediction within the selected sample.

The selected false-alarm examples exhibited
overprediction.

These directions are consistent with the error-selection
protocol and must not be interpreted as independent
evidence of global model bias.

## 6. Signal quality and feature characteristics

| Feature | Missed-high | False-alarm |
|---|---:|---:|
| Mean FHR missingness (%) | 4.84 | 11.11 |
| Mean UA missingness (%) | 7.40 | 2.35 |
| Mean AFM missingness (%) | 81.82 | 79.75 |
| Mean FHR standard deviation (bpm) | 15.4957 | 21.1479 |
| Mean longest FHR missing interval (s) | 15.55 | 22.35 |
| Mean raw FHR jump count | 1.05 | 1.05 |
| Segments containing FHR jumps | 15 | 11 |
| Mean FHR decrease candidate count | 1.15 | 2.00 |
| Mean FHR percentage above 160 bpm | 17.5894 | 5.2415 |
| Mean UA constant-run count >=60 s | 0.95 | 0.65 |
| Segments with UA constant runs >=60 s | 10 | 8 |
| Mean maximum UA constant-run duration (s) | 135.00 | 163.20 |
| Entirely missing UA channels | 1 | 0 |
| Entirely missing AFM channels | 0 | 1 |

### 6.1 FHR missingness and variability

False-alarm examples exhibited higher mean FHR
missingness and higher mean FHR standard deviation
than missed-high examples.

Their longest missing intervals were also longer
on average.

These descriptive differences motivate further
investigation of the relationship between signal
quality features and review-selection errors.

They do not demonstrate that missingness or variability
caused the observed errors.

### 6.2 Elevated FHR values and transient changes

Missed-high examples exhibited a higher mean percentage
of FHR values above 160 bpm.

Several missed-high examples contained sustained
elevated values or pronounced transient decreases
despite relatively low missingness.

Both categories contained abrupt FHR changes.

The mean raw jump count was identical between
categories, although the number of segments containing
at least one jump differed.

The decrease candidate features are algorithmically
derived signal descriptors, not clinically confirmed
deceleration events.

### 6.3 UA characteristics

Prolonged constant UA regions were present in both
error categories.

Ten missed-high and eight false-alarm examples
contained constant regions lasting at least 60 seconds.

One missed-high example contained an entirely missing
UA channel.

This extreme observation contributes to the higher
mean UA missingness in the missed-high category.

The selected examples do not establish UA missingness
or constant regions as independent causes of errors.

### 6.4 AFM availability

AFM missingness remained high in both categories.

The recorded AFM values are constant where available;
therefore, AFM is interpreted as an availability
indicator rather than fetal movement intensity.

One false-alarm example contained no valid AFM samples.

## 7. Individual descriptive case review

All 40 selected examples were visually reviewed using
their raw FHR, UA and AFM availability plots.

The visual observations were matched to the official
segment identifiers and stored alongside numerical
features and prediction errors.

Selected illustrative examples include:

| Segment | Category | Observation |
|---|---|---|
| 3151 | Missed-high | Largest selected underprediction; sustained elevated FHR and sharp decrease |
| 3697 | Missed-high | Entirely missing UA channel |
| 1503 | Missed-high | Very low FHR missingness and pronounced decrease |
| 194 | Missed-high | Very low FHR missingness with fluctuations |
| 503 | False-alarm | Largest selected overprediction |
| 2309 | False-alarm | FHR missingness of approximately 26.37% |
| 3447 | False-alarm | Entirely unavailable AFM channel |
| 8 | False-alarm | FHR missingness of approximately 20.02% |

The individual observations are descriptive annotations.
They have not been independently validated by a clinical
expert.

## 8. Figure 5

![Figure 5](../reports/error_analysis/rf-scenario-a-budget-20/figures/figure5.png)

**Figure 5. Review-selection error analysis for Scenario A.**
True versus mean predicted disagreement and channel-specific
missingness distributions for 20 missed-high and 20
false-alarm examples selected from held-out full-channel
Random Forest predictions at a 20% review budget.

Each selected segment exhibited its corresponding error
type across all three cross-validation repeats.

The distributions describe selected error cases rather
than population-level estimates. AFM is interpreted as
signal availability rather than fetal movement intensity.

## 9. Reproducibility

The analysis used existing validated held-out predictions.

No model was trained or refitted.

The original analysis produced:

- Six analysis CSV tables.
- Forty individual PNG figures.
- Forty individual PDF figures.
- Figure 5 in PNG and PDF formats.
- An artifact checksum table.
- A run manifest.

All 88 checksummed analysis artifacts passed integrity
verification.

The subsequent descriptive review produced:

- individual_case_review.csv
- error_pattern_summary.csv

The additional summary statistics were recalculated
directly from the selected examples and stored features.

### Artifact locations

- [Original error analysis](../reports/error_analysis/rf-scenario-a-budget-20/)
- [Run manifest](../reports/error_analysis/rf-scenario-a-budget-20/manifest.json)
- [Selected examples](../reports/error_analysis/rf-scenario-a-budget-20/selected_examples.csv)
- [Individual case review](../reports/error_analysis_review/rf-scenario-a-budget-20/individual_case_review.csv)
- [Pattern summary](../reports/error_analysis_review/rf-scenario-a-budget-20/error_pattern_summary.csv)
- [Figure 5 PDF](../reports/error_analysis/rf-scenario-a-budget-20/figures/figure5.pdf)

## 10. Limitations

- The analysis is restricted to one model, scenario,
  channel condition and review budget.
- The 40 examples were deterministically selected and
  are not a representative random sample.
- No population-level inference is performed.
- No causal relationship between signal characteristics
  and model errors is established.
- The repeated predictions are not independent observations.
- Source record groups are not confirmed patient identifiers.
- Only three expert ratings are available.
- No external validation dataset is available.
- Clinical outcome labels are unavailable.
- AFM represents availability rather than movement intensity.
- The sampling frequency is assumed to be 1 Hz.
- Visual annotations require independent expert review.
- The model, budget and scientific interpretation remain
  subject to academic approval.

## 11. Conclusion

The real review-selection error analysis successfully
identified and characterized 20 persistent missed-high
and 20 persistent false-alarm segments.

The selected false-alarm examples exhibited higher mean
FHR missingness and variability, while missed-high
examples exhibited a higher mean proportion of elevated
FHR values.

UA constant regions and limited AFM availability were
observed in both categories.

The findings provide descriptive evidence for further
investigation of disagreement prediction errors and
support transparent reporting of model limitations.

They do not establish clinical diagnostic performance
or causal explanations for model errors.

Technical execution is complete. Academic approval
and clinical expert assessment remain pending.


---

## Supplementary Analysis: XGBoost and Review Budget Comparison

### Experimental configuration

The original Random Forest error analysis was extended
to XGBoost under Scenario A using the D_SD target.

Three configurations were evaluated:

- Random Forest at a 20% review budget.
- XGBoost at a 20% review budget.
- XGBoost at a 10% review budget.

All analyses used existing held-out predictions.
No model retraining was performed.

### Review-selection performance

| Model | Budget | TP | FN | FP | TN | Recall (%) | Precision (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF | 20% | 1873 | 343 | 343 | 8544 | 84.7175 | 84.4570 |
| XGBoost | 20% | 1924 | 292 | 292 | 8595 | 87.0010 | 86.7086 |
| XGBoost | 10% | 1093 | 1123 | 11 | 8876 | 49.5799 | 98.9571 |

Recall and precision represent mean outer-fold metrics.
Confusion counts are aggregated across three repeats
and five outer folds.

At the same 20% review budget, XGBoost identified
51 additional high-disagreement prediction records.

Both missed-high and false-alarm counts decreased
from 343 to 292, corresponding to a descriptive
relative reduction of 14.87%.

The recall improvement was 2.28 percentage points,
and the precision improvement was 2.25 percentage points.

These comparisons are descriptive and do not establish
statistical significance.

### Matched error comparison

All 11,103 prediction records were matched between
RF and XGBoost using sequence_id and repeat.

Source groups, outer folds, observed targets,
and high-disagreement labels were aligned.

| Error category | Shared | RF only | XGBoost only |
|---|---:|---:|---:|
| Missed-high | 217 | 126 | 75 |
| False-alarm | 212 | 131 | 80 |

These counts refer to repeated held-out prediction
records rather than independent segments.

### XGBoost at the 10% review budget

At the 10% budget, XGBoost selected 1,104 prediction
records, including 1,093 true positives and
11 false alarms.

Mean outer-fold recall was 49.5799%, while mean
outer-fold precision was 98.9571%.

This illustrates the trade-off between review
capacity and the proportion of high-disagreement
records retrieved.

Twenty missed-high and five false-alarm segments
were selected for descriptive case analysis.

The smaller false-alarm sample was retained without
artificial duplication.

### Signal-quality characteristics

Mean characteristics of selected error examples:

| Configuration | Error type | N | FHR missing (%) | FHR SD | Longest FHR gap (s) | Raw FHR jumps | Longest UA constant run (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| XGBoost 20% | Missed-high | 20 | 5.09 | 16.2640 | 13.85 | 1.15 | 125.75 |
| XGBoost 20% | False-alarm | 20 | 12.13 | 20.6585 | 20.20 | 1.55 | 173.15 |
| XGBoost 10% | Missed-high | 20 | 7.86 | 17.9572 | 20.10 | 1.25 | 179.15 |
| XGBoost 10% | False-alarm | 5 | 27.75 | 27.5065 | 26.80 | 5.40 | 311.40 |

Selected false-alarm examples exhibited higher mean
FHR missingness than selected missed-high examples
under all three evaluated configurations.

For RF at the 20% budget, the corresponding
missingness values were 11.11% and 4.84%.

This pattern is consistent with an association
between signal-quality characteristics and selected
review-selection errors.

However, the examples were deterministically selected
and are not representative random samples.
No causal relationship is established.

### Prediction-error characteristics

| Configuration | Mean signed error: missed-high | Mean signed error: false-alarm |
|---|---:|---:|
| RF 20% | -2.637618 | 1.549541 |
| XGBoost 20% | -1.448632 | 1.092953 |
| XGBoost 10% | -1.218465 | 1.912022 |

The selected missed-high examples showed
underestimation of expert disagreement, whereas
the selected false-alarm examples showed
overestimation on average.

The selected case sets differ across configurations.
These case-level summaries must not be interpreted
as unbiased model-wide error estimates.

### Review outputs

Quantitative case reviews were saved under:

- `reports/error_analysis_review/xgboost-scenario-a-budget-20/`
- `reports/error_analysis_review/xgboost-scenario-a-budget-10/`

Each directory contains:

- `individual_case_review.csv`
- `error_pattern_summary.csv`

The two XGBoost configurations contain 65 case records
in total, not necessarily 65 distinct segments.

### Limitations and interpretation

The XGBoost annotations are AI-assisted,
feature-based descriptive summaries.

Individual visual review and independent clinical
validation remain pending.

The RF descriptive annotations were also AI-assisted
and should not be interpreted as independent human
or clinical assessment.

AFM characteristics represent recorded availability,
not validated fetal movement intensity.

The five false-alarm examples at the 10% budget
constitute a particularly small descriptive sample.

Repeated predictions are not statistically independent.

Final academic approval, manuscript integration,
figure approval, and publication permissions
remain pending.
