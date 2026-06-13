# DriftGuard — Concept Drift-Aware Anomaly Detection

Anomaly detection for agricultural IoT sensor streams, designed to handle concept drift — the problem where a model trained on summer soil conditions starts misfiring in winter because the data distribution has shifted.

DriftGuard compares static anomaly detectors against adaptive ones, with drift detectors triggering model retraining when the stream changes.

## The problem

Standard anomaly detectors (Isolation Forest, One-Class SVM) are trained once and assume the data distribution stays fixed. Agricultural sensor data has strong seasonal variation — a 6% anomaly rate that looks normal in one season can be noise in another. DriftGuard detects when drift occurs and re-adapts the model.

## What it does

- Simulates 7 seasons of IoT sensor data (500 samples/season, 6% anomaly rate)
- Constructs drift signals and runs drift detectors (ADWIN, Page-Hinkley, DDM via `river`)
- Trains and compares: Isolation Forest, One-Class SVM, and a small Autoencoder
- Static vs adaptive experiment loop: adaptive models retrain on drift detection
- Evaluates with F1, precision, recall, confusion matrix per season
- Generates figures + exports a PDF report via ReportLab

## Results summary

Adaptive models consistently outperform static ones across seasons with high drift. Isolation Forest + ADWIN provides the best balance of detection speed and F1.

## Stack

`scikit-learn` · `river` · `tensorflow/keras` · `numpy` · `pandas` · `matplotlib` · `seaborn` · `reportlab` · `streamlit`

## Run

```bash
pip install -r requirements.txt
python notebook/driftguard_notebook.py   # full experiment + figures + PDF
streamlit run streamlit_app/app.py       # interactive dashboard
```

Output goes to `/mnt/user-data/outputs/driftguard_all` by default (configurable via `OUT_DIR`).
