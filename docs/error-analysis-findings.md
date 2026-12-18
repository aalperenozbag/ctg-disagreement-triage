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
