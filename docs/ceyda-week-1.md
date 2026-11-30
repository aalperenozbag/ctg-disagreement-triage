# WEEK 1 PROGRESS REPORT
## Dataset Inspection and Data Loading

### 1. Objective

The main objective of the first week was to examine the Fırat CTG dataset, understand its structure, verify the expected dataset dimensions, and prepare a Python-based data loading process.

This stage was necessary to ensure that subsequent signal quality analyses and feature extraction procedures would be performed on correctly loaded and understood data.

### 2. Dataset Overview

The project uses the Fırat CTG dataset, provided in the Excel file:

`CTG_dataset_Zenodo_revised.xlsx`

The dataset contains cardiotocography (CTG) recordings represented as synchronized signal segments.

Each segment includes three signal channels:

- **FHR (Fetal Heart Rate):** Represents fetal heart rate measurements.
- **UA (Uterine Activity):** Represents uterine activity measurements.
- **AFM (Fetal Movement):** Represents fetal movement measurements.

In addition to the signal channels, the dataset contains three expert ratings and metadata describing the segments and their source groups.

### 3. Dataset Loading and Structure Inspection

A Python data loading script was developed using the Pandas library.

The script uses the `pathlib` library to construct file paths relative to the project directory. This makes the data loading process less dependent on the computer's absolute file path.

The Excel file was successfully loaded and its structure was examined.

The following dataset dimensions were verified:

| Dataset property | Verified value |
|---|---:|
| Total number of segments | 3,701 |
| Unique sequence IDs | 3,701 |
| Source record groups | 1,357 |
| Number of columns | 11 |
| Samples per signal channel | 1,024 |
| Number of signal channels | 3 |

Each segment contains 1,024 temporally aligned samples for FHR, UA, and AFM.

### 4. Data Dictionary and Column Inspection

All 11 dataset columns were identified and examined.

| Column | Description |
|---|---|
| `sequence_id` | Unique identifier of each CTG segment |
| `source_record_group` | Identifier representing the source record group |
| `source_segment_index` | Segment order within the source group |
| `benchmark_split` | Predefined train, validation, or test partition |
| `fhr` | Fetal heart rate signal |
| `ua` | Uterine activity signal |
| `afm` | Fetal movement signal |
| `doctor1` | First expert rating |
| `doctor2` | Second expert rating |
| `doctor3` | Third expert rating |
| `doctoravg` | Arithmetic mean of the three expert ratings |

The signal columns were found to contain list-like values stored as text in the Excel file. Therefore, `ast.literal_eval` was used to interpret these values as Python lists when necessary.

This allowed the signal data to be inspected and processed programmatically.

### 5. Benchmark Split Inspection

The predefined benchmark partitions were also examined.

| Partition | Number of segments |
|---|---:|
| Train | 2,368 |
| Validation | 592 |
| Test | 741 |
| **Total** | **3,701** |

The partition counts sum to the total number of segments.

### 6. Technical Implementation

The following project files were used or prepared during this stage:

- `src/load_data.py`: Loads the Excel dataset using a project-relative path.
- `src/check_dataset.py`: Used for inspecting dataset dimensions, columns, and signal structure.
- `data/raw/CTG_dataset_Zenodo_revised.xlsx`: Original dataset file.

The original Excel dataset was preserved without modifying its contents.

### 7. Limitations and Data Considerations

The dataset identifiers require careful interpretation.

`sequence_id` identifies a segment rather than an individual patient. Similarly, `source_record_group` represents a source-record grouping and should not be interpreted as a patient identifier.

Consequently, patient-level independence cannot be established from these identifiers alone.

The dataset also provides no clinical outcome or demographic information that would allow the expert ratings to be independently validated against clinical outcomes.

### 8. Week 1 Outcome

The dataset was successfully loaded and its principal structural properties were verified.

The total number of segments, source groups, signal channels, samples per channel, and predefined benchmark partitions were confirmed.

The Python data loading process was established, providing the foundation for the signal quality analyses planned for the second week.

**Remaining documentation item:** The exact dataset license and formal citation should be checked against the original dataset record and documented before the final project submission.