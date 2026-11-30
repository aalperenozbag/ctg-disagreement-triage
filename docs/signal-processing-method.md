# Signal Processing Method
## Dataset Loading and Signal Quality Assessment

### 1. Data Loading

The Fırat CTG dataset was provided in Excel format and loaded into Python using the Pandas library.

The data loading procedure was implemented in `src/load_data.py`. Project-relative file paths were constructed using Python's `pathlib` library to make the script independent of a fixed absolute directory.

The signal values stored as list-like text in the Excel file were interpreted using `ast.literal_eval` when required.

The dataset contains 3,701 CTG segments. Each segment contains three synchronized signal channels:

- FHR (Fetal Heart Rate)
- UA (Uterine Activity)
- AFM (Fetal Movement)

Each channel contains 1,024 samples, corresponding to a 1,024-second segment at an effective sampling frequency of 1 Hz.

### 2. Signal Representation

The three signal channels were treated separately during quality assessment.

Each segment was represented by its corresponding sequence of signal samples. The channels were not assumed to have identical availability or quality characteristics.

The original dataset was preserved, and quality measurements were calculated from the released dataset without modifying the source Excel file.

### 3. Missing and Unavailable Samples

The dataset documentation states that original signal values of 0 and 255 were treated as non-clinical or unavailable values during preprocessing and converted to missing values.

Therefore, the released Excel file does not preserve the original separate counts of raw zero and 255 values.

In the current quality analysis:

- `missing_ratio` measures the proportion of NaN samples.
- `zero_ratio` measures any remaining literal zero values.
- `invalid_ratio` measures any remaining literal 255 values.
- The longest unavailable duration considers NaN, zero, and 255 samples.

Because the remaining zero and 255 ratios were constant at zero in the released dataset, their original raw proportions could not be estimated.

### 4. Signal Quality Measurements

The following measurements were calculated for each segment and signal channel.

#### 4.1. Missing Ratio

The missing ratio represents the proportion of missing samples:

\[
MissingRatio = \frac{N_{missing}}{N_{total}}
\]

#### 4.2. Zero and Invalid Ratios

The zero ratio and invalid ratio represent the proportions of remaining literal values equal to 0 and 255, respectively.

These measurements were retained for completeness, although both were constant at zero in the released dataset.

#### 4.3. Longest Unavailable Duration

The longest consecutive run of unavailable samples was calculated for each channel.

Unavailable samples were defined as NaN, 0, or 255.

Since the signal resolution is 1 Hz, the number of consecutive unavailable samples corresponds to the duration in seconds.

### 5. Expert Disagreement Measurements

Two disagreement targets were calculated from the three expert ratings.

`D_SD` represents the sample standard deviation of the three expert ratings.

`D_B` represents the average absolute deviation of the second and third expert ratings from the first expert rating.

These targets were used to investigate whether signal quality measurements were associated with expert disagreement.

### 6. Statistical Analysis

Spearman rank correlation was used to examine the relationships between signal quality measurements and expert disagreement.

Additionally, segments were divided into low, medium, and high missingness groups using the one-third and two-thirds quantiles of each channel's missing ratio.

The group-level disagreement distributions were compared using the Kruskal-Wallis test.

An additional sensitivity analysis was conducted for AFM by excluding segments with a missing ratio equal to 1.0.

### 7. Current Findings

The initial quality assessment showed different missing-data patterns across the channels.

Mean missing ratios were:

- FHR: 5.63%
- UA: 1.87%
- AFM: 83.62%

FHR missingness showed a strong positive association with expert disagreement. UA showed a weaker positive association, while AFM showed a negative association.

These relationships were also investigated using missingness-stratified group comparisons.

The findings are observational and should not be interpreted as evidence of causality.

### 8. Pending Signal Processing Tasks

The current stage focuses on data loading and signal quality assessment. The following tasks remain planned for the next stage:

- Inspecting FHR signal artifacts.
- Investigating the handling of short signal gaps, including gaps shorter than 15 seconds, according to the project's processing guidance.
- Developing and documenting signal cleaning procedures.
- Extracting signal-level features from FHR, UA, and AFM.
- Inspecting 10 randomly selected CTG segments visually.
- Creating the first version of `features.csv`.
- Preparing a feature dictionary.

These procedures have not yet been completed and will be documented after implementation and verification.

### 9. Reproducibility

The current analysis scripts are:

- `src/load_data.py`
- `src/quality_analysis.py`
- `src/signal_strata_analysis.py`
- `src/plot_signal_strata.py`

The generated outputs are stored in the `results/` and `figures/` directories.

The original Excel dataset remains unchanged.