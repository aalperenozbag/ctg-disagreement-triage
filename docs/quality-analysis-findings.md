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