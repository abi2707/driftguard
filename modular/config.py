"""
config.py — Central configuration for DriftGuard pipeline.
Edit here to tune the entire experiment without touching other files.
"""
import os

SEED             = 42
OUT_DIR          = "./output"

# Stream
N_SEASONS        = 7
SAMPLES_SEASON   = 500
ANOMALY_RATE     = 0.06

FEATURES = ["ph","moisture","temperature","phosphorus","potassium","soil_ec","urea","tsp"]
SEASON_NAMES = ["Baseline","Monsoon","Summer","Post-rain","Harvest","Late-season","Early-dry"]

# Evaluation
WINDOW_SIZE      = 80
RETRAIN_LIMIT    = 300

# LSTM
LSTM_SEQ_LEN     = 12
LSTM_EPOCHS      = 15
LSTM_BATCH       = 64
LSTM_THR_PCT     = 97

# Sklearn
IF_N_ESTIMATORS  = 200
ANOMALY_MODELS   = ["Isolation Forest", "One-Class SVM", "LSTM Autoencoder"]

# Drift detectors
ADWIN_DELTA      = 0.002
KSWIN_WINDOW     = 80
KSWIN_STAT       = 25
KSWIN_ALPHA      = 0.005
PH_MIN_INST      = 20
PH_DELTA         = 0.005
PH_THRESHOLD     = 30
PH_ALPHA         = 0.9999

# Colors
COLORS = dict(
    purple="#7F77DD", teal="#1D9E75", amber="#EF9F27",
    coral="#D85A30",  gray="#888780", blue="#378ADD",
    static="#7F77DD", adapt="#1D9E75", drift_c="#EF9F27", anom="#D85A30",
)
SEASON_BG = ["#EEF0FF","#E0F6EE","#FFF5E6","#E6F6FF","#FFF0EA","#EAFFF2","#F5F0FF"]

os.makedirs(OUT_DIR, exist_ok=True)
