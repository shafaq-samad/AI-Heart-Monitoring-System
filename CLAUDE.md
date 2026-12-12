# Heartbeat Classification (AI Lab project)

The Artificial Intelligence lab project for Bahria University Karachi Campus (CSL-411, BSE-5B, Fall 2026). We train our own model that classifies single heartbeats from ECG recordings into the standard AAMI classes, evaluate it honestly, and wrap it in a small Streamlit app. It is a learning project, not a medical device, and the app and report say so.

Team of three: Muhammad Farhan (02-131242-038, team leader), Shafaq Abdul Samad (02-131242-017), Ammad Ahmed (02-131242-009). Theory teacher Engr. Reema Qaiser Khan, lab teacher Engr. Aamna.

The brief says: demo one week before the final exam, report on the LMS (late submission loses 1 mark). The report needs a problem statement, initial dataset findings, an explanation of the code, test results, and a conclusion with reflection. Re-read `docs/AI-Lab-Project-Brief-Fall-2026.docx` before changing scope. The submitted proposal is `docs/AI-Lab-Project-Proposal-Patient-Monitoring.docx`; read it first, it is the agreed plan.

## How the author wants to work

**No em dashes.** Not in code comments, documents, app copy, commit messages or chat.

**Never run `git commit` or `git push`.** Give the author the exact commands and let them run them.

**Verify the artifact, not the command that produced it.** A script that exits cleanly proves nothing. Open the metrics, look at the confusion matrix, run the app and use it. Say what was checked and what could not be.

**Copy voice: natural, short, plain.** No ad copy. No paragraph under a control to explain it.

**Never invent a result, a number or a source.** Every figure in the report comes from a run we can reproduce. Report negative results honestly: a model that fails on class S or F is a finding, not something to hide.

**Ask only for decisions that change the design.** Otherwise proceed and say what you assumed.

## Data

MIT-BIH Arrhythmia Database from PhysioNet (Open Data Commons Attribution licence): 48 half-hour two-lead recordings from 47 patients, 360 Hz, beat annotations by cardiologists. Read it with `wfdb`. Cite PhysioNet and the original paper in the report. Keep raw data in `data/raw/` and out of git (download script instead).

Classes follow AAMI EC57: **N** normal and bundle branch beats, **S** supraventricular ectopic, **V** ventricular ectopic, **F** fusion, **Q** unknown or paced. Map annotation symbols to these five in one place (`src/labels.py`) and test the map. The classes are heavily imbalanced; N dominates. Paced records (102, 104, 107, 217) are handled by the rule in the proposal; check it there.

## Evaluation rules (do not bend these)

1. **Split by patient, never by beat.** Beats from one patient never appear in both train and test (inter-patient split, for example the DS1/DS2 split from de Chazal et al., or grouped k-fold by record). A random beat split leaks and gives fake scores.
2. **Resample only the training set.** SMOTE or GAN-made synthetic beats go into training only. Never in validation or test. Mark synthetic beats in the data so a test can assert this.
3. **Fit every scaler and filter statistic on the training set only.**
4. **Report macro-F1 and per-class sensitivity and precision, plus the confusion matrix.** Accuracy alone is misleading with this imbalance and must never be the headline number.
5. Fix random seeds, log them, and report the spread over several seeds where it is cheap.
6. Compare against baselines: a majority-class model, a classical model on hand-made features (RR intervals, morphology), and the 1D CNN. A fancy model that does not beat the baseline is reported as such.

## Core and stretch

**Core (must be finished and working):** load and clean the data; filter and segment beats around R peaks; features and a classical baseline (scikit-learn); a trained 1D CNN (Keras); imbalance handling with SMOTE; the evaluation above; a Streamlit app where a user picks a record or uploads a CSV of a beat, sees the signal and the predicted class with probabilities; the report.

**Stretch (only after the core is solid and in the order the proposal lists them):** GAN-generated minority beats compared with SMOTE; signal filtering comparison; simple logical or rule-based inference on RR intervals combined with the model; a RAG or LangChain plus Ollama chatbot that answers questions about the results and the dataset (runs locally, grounded only in our documents, says "I don't know" otherwise). Cut stretch items before cutting core quality.

## Stack

Python 3.11 or newer in a virtual environment, `requirements.txt` with pinned versions. `wfdb`, NumPy, pandas, SciPy, scikit-learn, TensorFlow/Keras, imbalanced-learn, matplotlib, Streamlit, pytest. LangChain and Ollama only if the stretch chatbot is built. Keep notebooks for exploration only; the real code lives in `src/` and is imported by the app and the tests.

Layout:

```
src/        data loading, labels, preprocessing, features, models, evaluation
app/        Streamlit app (app.py, pages, ui.py helper, static/, .streamlit/)
notebooks/  exploration only
tests/      pytest: label map, leakage checks, shapes, metric functions
data/       raw/ (not in git), processed/
models/     saved models and the metrics they produced
reports/    figures and tables used in the report
docs/       brief, proposal, design system
```

## Design and UX (Streamlit)

Use the NAVCORP design system. A ready kit is in `docs/design-system/streamlit-kit/`; copy `static/` and `.streamlit/config.toml` into `app/` and build the UI like NAVCORP's `ui.py`: pages never carry their own styling, they call small helpers (apply the theme, page intro with breadcrumb and one lead sentence, a table helper, an empty-state helper, chart colours). The original `ui.py` is not copied here; if you need its pattern, look at `E:\NAVCORP_Deliverables\1_Shipping_Package\NAVCORP_v1.2\ui.py` when the USB is plugged in, or recreate the helpers from `navcorp.css`.

In short: navy `#000055` on white with one cool grey family, Geist for text, Big Shoulders Display uppercase navy for page titles, flat surfaces, radii 6, 8 and 12, motion only on hover and press, bundled fonts only (load them from `static/`, never from a font CDN). Red `#A12622` only for cautions. Charts use `["#000055","#4B55B8","#8D94D4","#5F6B7A","#B9BDDD","#2A2D52"]`. Alerts are bordered, not coloured. Empty states are a dashed card with an icon, a title and a hint.

Every prediction screen shows a plain disclaimer: this is a student project and not for medical use.

## Build order

1. Environment, data download script, load one record, plot a beat.
2. Labels, filtering, segmentation, the patient-wise split, and tests that prove no leakage.
3. Features and the classical baseline with the full evaluation.
4. The 1D CNN, then SMOTE, with before and after numbers.
5. Save the model and metrics; build the Streamlit app with the NAVCORP theme.
6. Report: problem statement, dataset findings (class counts, record counts, noise examples), code explanation, results and error analysis, conclusion and reflection.
7. Stretch items, one at a time.

## Environment notes

Windows. D: had about 18.8 GB free on 29 Nov 2026, enough for the project, a virtual environment with TensorFlow, and the dataset. Keep the environment and `data/raw/` out of git. Prefer CPU-sized models; a small 1D CNN trains fine on a laptop. Colab is allowed for training if needed, but save the model and the metrics back into the repo.

## Document rules

Times New Roman. Numbered headings, a table of contents with page numbers, a title page with the project title and all members' IDs, references for every source. Present this project on its own terms.

## Definition of done for any step

It ran for real, the numbers were read and sanity-checked, a test covers anything that could leak or silently break, the UI follows the design system, and the author has the commit commands.
