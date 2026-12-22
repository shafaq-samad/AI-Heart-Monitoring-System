# Shafaq Abdul Samad: Application and Evaluation

## 1. My module

I own the Streamlit application and evaluation module: patient monitor, data exploration, evaluation, CSV upload and exports, illustrative alerts, and related tests. This is a student project, not a medical device.

## 2. How to run the app and tests

From the repository root, with the project environment and model/data files available:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
.\.venv\Scripts\python.exe -m pytest -q
```

## 3. Done

| Item | Main files | How checked |
|---|---|---|
| Five-page app and beat monitor | [app/app.py](./app/app.py), [app/pages_src/](./app/pages_src/) | App started and page-load tests pass. Monitor has beat navigation, predictions, probabilities, confidence, heart rate and alerts. |
| Themes, local fonts and disclaimer | [.streamlit/config.toml](./.streamlit/config.toml), [app/theme.py](./app/theme.py), [app/static/fonts/](./app/static/fonts/) | Config, fonts and licences exist; page tests check the disclaimer. |
| Data exploration | [app/pages_src/data_exploration.py](./app/pages_src/data_exploration.py), [app/lib/exploration.py](./app/lib/exploration.py) | Shows split/class counts, examples, patient differences, paced exclusions and raw/filtered noise when raw data is available. |
| CSV upload and four exports | [app/pages_src/csv_upload.py](./app/pages_src/csv_upload.py), [app/lib/](./app/lib/), [app/static/sample/sample_beats.csv](./app/static/sample/sample_beats.csv) | Upload/export tests pass. Shared helpers cover model loading, prediction, alerts, exploration, evaluation, CSV validation, analysis and export. |
| Alerts and evaluation | [app/lib/alerts.py](./app/lib/alerts.py), [app/pages_src/alert_settings.py](./app/pages_src/alert_settings.py), [app/pages_src/evaluation_comparison.py](./app/pages_src/evaluation_comparison.py) | Alert thresholds are configurable and non-clinical. Evaluation shows CNN/baseline metrics, class scores, confusion matrices, seeds and batched timing. |
| Tests | [tests/](./tests/), [models/cnn_metrics.json](./models/cnn_metrics.json) | **98 passed in 64.28 seconds.** Tests cover patient leakage and keep SMOTE output in training only. |

## 4. Left, in priority order

1. **Classical baseline and per-patient results.** Ammad owns the classical model. `models/classical_metrics.json` is absent and no available Git ref is an Ammad branch. Available refs: `main`, `module2/app_eval`, `origin/main`, `origin/module1/deep-learning`. An un-fetched branch is **UNVERIFIED**. The Evaluation page has no per-patient results.
2. **Robustness tests.** No extra-noise or removed-signal tests exist. Confirm ownership with Ammad, then add focused tests.
3. **Final report.** No final report is in `reports/`. Prepare it with the brief's content and the required Times New Roman, numbered headings, page-numbered contents, title page, screenshots, results, reflection, references and disclaimer.
4. **NAVCORP details.** [app/theme.py](./app/theme.py) defines five chart colours per theme, not the six in [CLAUDE.md](./CLAUDE.md); titles are not forced uppercase.
5. **Nested URL routing.** Direct `/data_exploration` displayed the page without a Streamlit exception, but health and host-config requests returned 404.
6. **Manual checks and practice.** My checks of both themes, all four downloads and printing HTML to PDF are **UNVERIFIED**. Demo/viva readiness is **UNVERIFIED**; practise the split, comparison, upload, alerts, exports and limitations.
7. **Stretch PDF.** The report export is HTML with print styling, not native PDF. Printing it to PDF is a manual check.

## 5. Key results and data split

The data contains **98,728 beats** from **43 records and patients**. The split is patient-wise:

| Split | Beats | Records | N | S | V | F | Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 39,883 | 17 | 35,897 | 613 | 2,983 | 382 | 8 |
| Validation | 9,154 | 4 | 8,314 | 203 | 607 | 30 | 0 |
| Test | 49,691 | 22 | 44,239 | 1,837 | 3,220 | 388 | 7 |

The saved choice is SMOTE, seed 42. Test macro-F1 is **0.3934** versus **0.1884** for the majority baseline. Accuracy is **0.8769** versus **0.8903**, so it is misleading alone. Sensitivity is **13.50% for S**, **3.61% for F**, and **0% for Q**, which has only 7 test beats.

## 6. Known limitations

- Few S and F beats are detected; seven Q test beats are too few for a reliable conclusion.
- Uploaded beats are not band-pass filtered. Missing RR-ratio columns can make the first nine rows differ from training.
- Heart rate uses one RR interval, so alerts can repeat. Evaluation timing is batched average time per beat, not single-beat latency.

## 7. Notes for demo and viva

Show a record and beat, explain the patient-wise split and why accuracy misleads, then compare the majority baseline with the CNN. Explain the leakage and SMOTE tests. Demonstrate upload, alerts and downloads. Be direct about rare classes, missing classical results, filtering and the non-medical disclaimer.
