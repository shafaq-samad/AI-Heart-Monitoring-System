# Demo files for the CSV Upload page

Each file has 40 beats in a row from one test patient. The model never trained on these patients. The parts were chosen to show one thing each, so they do not measure how good the model is. Rebuild them with `python -m src.demo_files`.

| File | Test record | What you see |
|---|---|---|
| 1_normal_patient.csv | 103 | 40 of 40 right, no alert |
| 2_ventricular_alert.csv | 200 | 40 of 40 right, 16 ventricular beats, 4 critical alerts |
| 3_new_patient_no_labels.csv | 221 | No labels, so only predictions: 32 N, 7 V, 1 F, and 2 critical alerts |
| 4_hard_patient.csv | 232 | 11 of 40 right. All 29 S beats are missed |
| 5_damaged_rows.csv | 200 | 3 broken rows are dropped with a reason, the other 37 still work |
| 6_wrong_format.csv | 103 | A column is missing, so the file is refused with a clear message |
