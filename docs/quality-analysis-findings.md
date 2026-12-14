# Signal Quality and Expert Disagreement Analysis

## 1. Signal Quality Assessment

Signal quality was evaluated separately for FHR, UA, and AFM channels across 3,701 CTG segments.

The mean missing-value ratios were 5.63% for FHR, 1.87% for UA, and 83.62% for AFM.

The AFM channel exhibited substantially higher missingness compared with the other two channels. The maximum consecutive unavailable duration reached 1,024 seconds for both AFM and UA, indicating that some segments contained entirely unavailable channel sequences.

## 2. Spearman Correlation Analysis

Spearman rank correlation was used to investigate the relationship between signal quality and expert disagreement.

A strong positive association was observed between FHR missingness and both disagreement targets (D_SD: ρ = 0.654; D_B: ρ = 0.654).

UA missingness showed weak positive associations with D_SD (ρ = 0.101) and D_B (ρ = 0.101).

AFM missingness showed negative associations with D_SD (ρ = -0.217) and D_B (ρ = -0.216). This finding requires further investigation because of the high proportion of missing AFM observations.

Zero-value and invalid-value ratios were constant in the released dataset and therefore their Spearman correlations could not be estimated.

## 3. Interpretation and Limitations

The results suggest that FHR signal missingness is associated with increased expert disagreement at the sequence level.

However, correlation does not establish causation. The AFM findings should be interpreted cautiously, particularly because of the high missingness in this channel.

The dataset documentation indicates that raw values of 0 and 255 were converted to missing values during preprocessing. Their original separate proportions cannot be recovered from the released data.

All findings are sequence-level and do not establish patient-level clinical validity.

### 4. AFM Kanalı Ek İncelemesi

AFM kanalındaki toplam 3.789.824 örnek incelenmiştir. Bunların 3.169.035'i (%83,62) eksik değerdir. Eksik olmayan örneklerin tamamı 60 değerindedir. İncelenen veri setinde 0 veya 255 değerine rastlanmamıştır.

Bu bulgu, AFM kanalının mevcut yayımlanmış veri setinde değişkenlik göstermediğini ortaya koymaktadır. Bu nedenle AFM üzerinden hareket sayısı, değişkenlik veya benzeri sinyal özelliklerinin hesaplanması mevcut haliyle uygun görünmemektedir. AFM kanalının ön işleme ve özellik çıkarımı aşamalarında sabit sinyal olarak ayrıca değerlendirilmesi gerekmektedir.

**Not:** Bu inceleme yayımlanmış Excel dosyasındaki değerleri kapsamaktadır. Orijinal cihaz verilerinin kodlanma biçimi hakkında ayrıca kaynak dokümantasyonu doğrulaması gereklidir.

## 5. Missing Gap Duration Analysis

Missing-value intervals were analyzed separately for the FHR and UA channels to determine the distribution of consecutive missing observations.

### FHR Channel

A total of 36,519 missing intervals were identified.

- 33,505 intervals were shorter than 15 seconds (1–14 seconds).
- 3,014 intervals were 15 seconds or longer.
- The maximum missing interval was 59 seconds.
- The mean interval duration was 5.84 seconds.
- The median interval duration was 3 seconds.

### UA Channel

A total of 8,153 missing intervals were identified.

- 6,437 intervals were shorter than 15 seconds (1–14 seconds).
- 1,716 intervals were 15 seconds or longer.
- The maximum missing interval was 1,024 seconds.
- The mean interval duration was 8.69 seconds.
- The median interval duration was 4 seconds.

### Interpretation

Most missing intervals in both channels were shorter than 15 seconds. However, longer missing intervals were also observed, particularly in the UA channel, where the longest interval reached 1,024 seconds.

According to the preprocessing plan, missing intervals shorter than 15 seconds will be interpolated, while intervals of 15 seconds or longer will remain as NaN.

This analysis describes the distribution of missing intervals before interpolation. No signal values were modified during this assessment.


## 6. UA Constant-Region Analysis

The UA signal was analyzed to identify consecutive samples with identical values. Missing values were treated as boundaries between separate regions.

The analysis identified:

- Total constant regions: 1,306,554
- Regions lasting at least 10 seconds: 47,044
- Regions lasting at least 30 seconds: 8,191
- Regions lasting at least 60 seconds: 2,688
- Mean constant-region duration: 2.85 seconds
- Median constant-region duration: 1 second
- Maximum constant-region duration: 1,024 seconds

A segment-level inspection identified 34 segments in which all 1,024 samples contained the same finite value. These segments represent approximately 0.92% of the dataset.

The constant values observed in these segments included values such as 8, 9, 10, 17, 20, and 21.

These segments are flagged as potentially low-information UA recordings. However, constant regions are not automatically classified as invalid because repeated values may also occur naturally in a signal.

No UA values were removed or modified during this analysis.

## 7. Kruskal–Wallis Analysis

Kruskal–Wallis tests were conducted to investigate whether inter-observer disagreement differed across signal-quality strata defined by channel-specific missing-data ratios.

The disagreement measures were:

- **D_SD:** Standard deviation of the three doctors' assessments.
- **D_B:** Mean absolute difference between doctor 1 and doctors 2 and 3.

Missingness groups were created using tertiles where the data distribution allowed three distinct groups. For UA, only two groups could be formed because of the distribution of missingness values.

The analysis produced six tests across FHR, UA, and AFM channels, using both disagreement measures. Benjamini–Hochberg correction was applied to account for multiple testing.

All six tests were statistically significant after correction (adjusted p < 0.05).

FHR showed the largest effect sizes (ε² approximately 0.345), indicating substantial differences in disagreement across its missingness groups. UA showed statistically significant but very small effect sizes (ε² approximately 0.006). AFM showed smaller effect sizes than FHR (ε² approximately 0.041).

Six completely missing AFM segments were excluded from the AFM comparison. AFM results require particular caution because all observed AFM values in the dataset are constant at 60, and the channel has a very high missing-data ratio.

The Kruskal–Wallis test identifies differences among groups but does not identify which specific groups differ. Post-hoc pairwise comparisons are therefore required before making group-specific conclusions.

**Output files:**
- `results/signal_strata_summary.csv`
- `results/signal_strata_tests.csv`

**Interpretation limitation:** Statistical significance does not necessarily indicate practical importance or a causal relationship. The results describe differences in disagreement across missingness strata and should not be interpreted as evidence that missing data causes observer disagreement.

## 8. Exploratory UA Candidate Event Analysis
An exploratory analysis was conducted to identify potential event-like patterns in the Uterine Activity (UA) signals across the CTG dataset.

The analysis aimed to characterize signal patterns that may resemble uterine activity events. Candidate events were identified using signal-derived characteristics. The following features were extracted for each CTG segment:
- UA missing ratio: Proportion of missing observations in the UA signal.
- UA unique count: Number of distinct non-missing signal values.
- UA saturation ratio: Proportion of observations classified as saturated.
- UA candidate count: Number of automatically detected candidate events.
- Mean candidate prominence: Average prominence of the detected candidate events.
- Mean candidate width: Average width of detected candidate events, measured in samples.
These features provide information about the availability, variability, and event-like patterns of the UA signal.
Interpretation and Limitations
The candidate event detection process is exploratory and does not represent clinically validated uterine contraction detection.

Several limitations should be considered:
- The dataset does not contain validated contraction annotations.
- Automatically detected events may represent signal fluctuations rather than actual uterine contractions.
- Missing values and low signal variability may affect event detection.
- Candidate prominence and width describe signal characteristics but do not independently establish clinical significance.
- Visual inspection of selected segments provides additional qualitative information but cannot replace expert validation.
Therefore, the extracted UA candidate event features should be interpreted as exploratory signal descriptors rather than confirmed clinical contraction measurements.

Conclusion: This analysis provides an initial characterization of potential UA events and establishes a basis for future work involving expert-annotated contraction data and validated event detection methods.

## 9. Association Between Signal Features and Expert Disagreement
Spearman correlation analysis was performed to investigate associations between extracted signal features and expert disagreement across 3,701 CTG segments.
FHR Features
Several FHR features showed strong associations with expert disagreement.

The strongest positive correlations included:
Feature	Spearman ρ
FHR coefficient of variation	0.810
FHR standard deviation	0.790
Percentage of FHR below 110	0.764
FHR standard deviation difference	0.728
Interpolated FHR ratio	0.694
FHR missing ratio	0.654
FHR range	0.650

Strong negative associations were also observed:
Feature	Spearman ρ
FHR 5th percentile	-0.665
FHR minimum	-0.632
Percentage of FHR between 110 and 160	-0.560

These findings indicate that several characteristics related to FHR variability, distribution, and signal quality are associated with differences in expert assessments.
Additional Channel Features
Other observed associations included:
- AFM valid count: ρ = 0.216
- AFM missing ratio: ρ = -0.216
- FHR-UA valid pair count: ρ = -0.345
The AFM findings should be interpreted cautiously because the observed AFM values are constant at 60 and the channel has substantial missingness.
Statistical Significance
Most reported associations were statistically significant after Benjamini–Hochberg correction.

The reported p-values displayed as 0.0 represent values below the numerical precision of the output, rather than mathematically exact zero.
Interpretation and Limitations
The results suggest that FHR variability and signal-quality characteristics are strongly associated with expert disagreement.

However, these associations do not establish causality or demonstrate that individual signal characteristics directly determine expert decisions.

Furthermore, the dataset contains multiple segments originating from the same source records. Consequently, observations may not be fully independent, and conventional correlation p-values may overestimate statistical evidence.

These findings should therefore be interpreted as exploratory, sequence-level associations rather than evidence of clinical validity.