
# CTG Dataset Data Dictionary

| Field | Description |
|---|---|
| sequence_id | Unique CTG segment identifier |
| source_record_group | Original de-identified export record group; not a patient ID |
| source_segment_index | Segment order within source group |
| benchmark_split | Train, validation or test partition |
| fhr | Fetal heart rate signal (1024 samples, 1 Hz) |
| ua | Uterine activity signal (1024 samples, 1 Hz) |
| afm | Automatic fetal movement signal (1024 samples, 1 Hz) |
| doctor1 | Expert 1 rating (0–100) |
| doctor2 | Expert 2 rating (0–100) |
| doctor3 | Expert 3 rating (0–100) |
| doctoravg | Arithmetic mean of three expert ratings |
