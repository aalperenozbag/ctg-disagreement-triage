# CTG Dataset Data Dictionary

| Field | Excel/Pandas type | Loaded representation | Description |
|---|---|---|---|
| `sequence_id` | int64 | int64 | Unique CTG segment identifier |
| `source_record_group` | int64 | int64 | De-identified source record group; not a patient ID |
| `source_segment_index` | int64 | int64 | Segment order within source group |
| `benchmark_split` | str | str | Original train, validation or test partition |
| `fhr` | Serialized text (str) | NumPy float64 array, 1024 samples | Fetal heart rate signal |
| `ua` | Serialized text (str) | NumPy float64 array, 1024 samples | Uterine activity signal |
| `afm` | Serialized text (str) | NumPy float64 array, 1024 samples | Automatic fetal movement signal |
| `doctor1` | float64 | float64 | Expert 1 rating |
| `doctor2` | float64 | float64 | Expert 2 rating |
| `doctor3` | float64 | float64 | Expert 3 rating |
| `doctoravg` | float64 | float64 | Arithmetic mean of expert ratings |

## Signal Representation

Signal sequences are stored as serialized text in the raw Excel file.
The loader converts these sequences into numerical NumPy arrays.
Unavailable observations are represented as NaN.

Each channel contains 3701 segments of 1024 samples.
Time-based calculations use the 1 Hz sampling assumption.

Source record groups must not be interpreted as patient identifiers.
The original benchmark split is retained as metadata.
