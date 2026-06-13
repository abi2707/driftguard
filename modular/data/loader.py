"""
data/loader.py — Data loading & preprocessing
Supports: synthetic 7-season stream OR real Kaggle CSV
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import FEATURES, N_SEASONS, SAMPLES_SEASON, ANOMALY_RATE, SEED
np.random.seed(SEED)

_BASE_MU  = np.array([6.5, 75., 28., 15., 130., 0.25, 50., 17.])
_BASE_SIG = np.array([0.3,  6., 2.5,  2.,  5.,  0.05, 5.,  1.5])
_DELTAS   = [
    np.zeros(8),
    np.array([ 0.3, 20., -5.,  2.,  5.,  0.05, 10.,  2.]),   # Monsoon
    np.array([-0.4,-18.,  8., -2., -5., -0.05, -6., -2.]),   # Summer
    np.array([ 0.2, 14., -3.,  1.,  3.,  0.03,  5.,  1.]),   # Post-rain
    np.array([-0.3,-12.,  6., -1., -3., -0.03, 16.,  2.]),   # Harvest
    np.array([0.15,  8.,  2.,  1.,  2.,  0.02,  6.,  1.]),   # Late-season
    np.array([-0.2,-15.,  4., -1., -2., -0.02, -3.,  1.]),   # Early-dry
]

N_FEATURES = len(FEATURES)

def season_distribution(idx):
    return _BASE_MU + _DELTAS[idx % len(_DELTAS)], _BASE_SIG

def make_synthetic_stream():
    segs, labs, seas = [], [], []
    for s in range(N_SEASONS):
        mu, sig = season_distribution(s)
        n = SAMPLES_SEASON
        X = np.column_stack([np.random.normal(mu[j], sig[j], n) for j in range(N_FEATURES)])
        y = np.zeros(n, dtype=int)
        ai = np.random.choice(n, int(n * ANOMALY_RATE), replace=False)
        X[ai] += np.random.uniform(4., 8., (len(ai), N_FEATURES)) * sig
        y[ai] = 1
        segs.append(X); labs.append(y); seas.extend([s]*n)
    df = pd.DataFrame(np.vstack(segs), columns=FEATURES)
    df["label"]  = np.concatenate(labs)
    df["season"] = seas
    return df

def load_csv(path):
    raw = pd.read_csv(path)
    # Normalize column names
    raw.columns = [c.strip().lower().replace(" ","_") for c in raw.columns]
    # Drop non-numeric columns
    raw = raw.drop(columns=[c for c in raw.columns if raw[c].dtype == object], errors='ignore')
    # Rename known columns to match FEATURES
    rename_map = {
        "t.s.p": "tsp",
        "m.o.p": "mop",
        "soil_ec": "soil_ec",
    }
    raw = raw.rename(columns=rename_map)
    # Select only FEATURES columns
    missing = [f for f in FEATURES if f not in raw.columns]
    if missing:
        mu, sig = season_distribution(0)
        for f in missing:
            idx = list(FEATURES).index(f)
            raw[f] = np.random.normal(mu[idx], sig[idx], len(raw))
    df = raw[FEATURES].copy()
    df = df.dropna().reset_index(drop=True)
    sc = StandardScaler()
    mse = np.mean(sc.fit_transform(df[FEATURES].values)**2, axis=1)
    df["label"]  = (mse > np.percentile(mse, 100*(1-ANOMALY_RATE))).astype(int)
    n = len(df); chunk = n // N_SEASONS
    seas = np.zeros(n, dtype=int)
    for s in range(N_SEASONS):
        seas[s*chunk:(s+1)*chunk if s < N_SEASONS-1 else n] = s
    df["season"] = seas
    return df

def get_init_train(df):
    mask = (df["season"]==0) & (df["label"]==0)
    return df.loc[mask, FEATURES].values.astype(np.float32)

def stream_arrays(df):
    return (df[FEATURES].values.astype(np.float32),
            df["label"].values.astype(int),
            df["season"].values.astype(int))
