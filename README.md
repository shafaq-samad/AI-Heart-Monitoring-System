# AI-Based Heartbeat Classification for IoT Patient Health Monitoring

Artificial Intelligence Lab (CSL-411) project, BSE-5B, Fall 2026, Bahria University Karachi Campus.

The system classifies single heartbeats from ECG recordings into the five AAMI classes and shows the result in a dashboard that imitates a wearable patient monitor.

> This is a student project. It is not a medical device and must not be used for medical decisions.

## Status

The core plan is done: data pipeline, patient split, CNN, three classical models, class weights and SMOTE, noise and lost-signal tests, per-patient results and the dashboard. The report is in `reports/`.

On unseen patients every model finds most ventricular beats and misses most supraventricular and fusion beats. The classical models score slightly higher than the CNN there.

| Model | Test macro-F1 (mean of three seeds) |
|---|---|
| Always normal | 0.188 |
| CNN with SMOTE, used in the dashboard | 0.381 |
| Random forest with class weights | 0.409 |
| Gradient boosting with SMOTE | 0.417 |
| Logistic regression with class weights | 0.444 |

Each model is shown with the imbalance method that did best on the validation patients. All numbers are in `models/*.json`.

## Run it

On Windows, create the environment in a short path. Some TensorFlow file names are too long for a deep folder.

```powershell
python -m venv D:\hb
D:\hb\Scripts\python.exe -m pip install -r requirements.txt
D:\hb\Scripts\python.exe -m src.download
D:\hb\Scripts\python.exe -m src.preprocess
D:\hb\Scripts\python.exe -m pytest
```

Then double-click `start_app.bat`, or run `D:\hb\Scripts\python.exe -m streamlit run app/app.py`.

The trained models are in the repository. To make them again:

```powershell
D:\hb\Scripts\python.exe -m src.train
D:\hb\Scripts\python.exe -m src.classical
D:\hb\Scripts\python.exe -m src.robustness
D:\hb\Scripts\python.exe -m src.learning_curve
D:\hb\Scripts\python.exe -m src.report_figures
```

## Classes

| Class | Meaning |
|---|---|
| N | Normal and bundle branch block beats |
| S | Supraventricular ectopic beats |
| V | Ventricular ectopic beats |
| F | Fusion beats |
| Q | Unknown or paced beats |

## Data

[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/) from PhysioNet: 48 half-hour two-channel recordings from 47 subjects, sampled at 360 Hz, under the Open Data Commons Attribution License. The data is not stored in this repository. The four paced records (102, 104, 107, 217) are left out.

## Plan

**Core**

- Filtering, beat segmentation and a train, validation and test split by patient
- Baselines, classical models on beat features and a 1D convolutional neural network
- Class weights and SMOTE for class imbalance
- Macro F1, per-class sensitivity and precision, and confusion matrices
- Tests with added noise and missing signal
- Streamlit dashboard with a monitor replay, rule-based alerts, and CSV upload and export

**Stretch, if time allows**

- GAN-based oversampling
- Local AI assistant
- PDF report
- Denoising comparison

The full plan is in the [project proposal](docs/AI-Lab-Project-Proposal-Patient-Monitoring.pdf).

## Stack

Python, wfdb, NumPy, pandas, SciPy, scikit-learn, imbalanced-learn, TensorFlow with Keras, matplotlib and Streamlit.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Data loading, preprocessing, features, models, evaluation |
| `app/` | Streamlit dashboard |
| `tests/` | pytest tests |
| `notebooks/` | Exploration |
| `data/` | Raw and processed data, not committed |
| `models/` | Saved models and their metrics |
| `reports/` | Figures and tables for the report |
| `docs/` | Brief, proposal and design system |

## Team

| Member | Module |
|---|---|
| Muhammad Farhan (leader) | Deep learning |
| Shafaq Abdul Samad | Application and evaluation |
| Ammad Ahmed | Data and classical models |

## References

1. G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," *IEEE Eng. Med. Biol. Mag.*, vol. 20, no. 3, pp. 45-50, 2001.
2. A. L. Goldberger et al., "PhysioBank, PhysioToolkit, and PhysioNet," *Circulation*, vol. 101, no. 23, pp. e215-e220, 2000.
