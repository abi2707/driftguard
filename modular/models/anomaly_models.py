"""
models/anomaly_models.py — Anomaly detection models
Unified interface: fit(X_normal) / predict(X) / score(X)

Classes: IsolationForestModel, OneClassSVMModel, LSTMAutoencoderModel
Factory: get_model(name)
"""
import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
from tensorflow.keras import layers, models
from tensorflow.keras import callbacks as kcb

from config import (SEED, ANOMALY_RATE, IF_N_ESTIMATORS,
                    LSTM_SEQ_LEN, LSTM_EPOCHS, LSTM_BATCH, LSTM_THR_PCT)

np.random.seed(SEED); tf.random.set_seed(SEED)


# ── Base ──────────────────────────────────────────────────────────────
class BaseAnomalyModel:
    name = "Base"
    def fit(self, X): raise NotImplementedError
    def predict(self, X): raise NotImplementedError   # returns 0/1 array
    def score(self, X): raise NotImplementedError     # returns float array


# ── Isolation Forest ──────────────────────────────────────────────────
class IsolationForestModel(BaseAnomalyModel):
    """
    Isolation Forest: isolates anomalies by random feature-space partitioning.
    Anomalies reach leaf nodes in fewer splits → shorter average path length.
    Contamination = expected anomaly fraction.
    """
    name = "Isolation Forest"

    def __init__(self):
        self._scaler = StandardScaler()
        self._model  = IsolationForest(n_estimators=IF_N_ESTIMATORS,
                                       contamination=ANOMALY_RATE,
                                       random_state=SEED, n_jobs=-1)
    def fit(self, X):
        self._scaler.fit(X)
        self._model.fit(self._scaler.transform(X))
        return self

    def predict(self, X):
        return np.where(self._model.predict(self._scaler.transform(X)) == -1, 1, 0)

    def score(self, X):
        return -self._model.decision_function(self._scaler.transform(X))


# ── One-Class SVM ─────────────────────────────────────────────────────
class OneClassSVMModel(BaseAnomalyModel):
    """
    One-Class SVM: learns a tight hypersphere around normal data.
    Samples outside the sphere are anomalies.
    Fastest to retrain — ideal for edge deployment.
    """
    name = "One-Class SVM"

    def __init__(self):
        self._scaler = StandardScaler()
        self._model  = OneClassSVM(nu=ANOMALY_RATE, kernel="rbf", gamma="scale")

    def fit(self, X):
        self._scaler.fit(X)
        self._model.fit(self._scaler.transform(X))
        return self

    def predict(self, X):
        return np.where(self._model.predict(self._scaler.transform(X)) == -1, 1, 0)

    def score(self, X):
        return -self._model.decision_function(self._scaler.transform(X))


# ── LSTM Autoencoder ──────────────────────────────────────────────────
def _build_ae(n_feat, seq_len):
    inp = layers.Input(shape=(seq_len, n_feat))
    x   = layers.LSTM(24, activation="tanh", return_sequences=False)(inp)
    x   = layers.RepeatVector(seq_len)(x)
    x   = layers.LSTM(24, activation="tanh", return_sequences=True)(x)
    out = layers.TimeDistributed(layers.Dense(n_feat))(x)
    m   = models.Model(inp, out); m.compile(optimizer="adam", loss="mse")
    return m

def _make_seqs(X, seq_len):
    return np.stack([X[i:i+seq_len] for i in range(len(X)-seq_len+1)])

def _rec_err(model, Xs):
    return np.mean((Xs - model.predict(Xs, verbose=0))**2, axis=(1,2))


class LSTMAutoencoderModel(BaseAnomalyModel):
    """
    LSTM Autoencoder: learns to reconstruct normal temporal sequences.
    Anomalies produce high reconstruction error → threshold → binary label.
    Threshold = LSTM_THR_PCT percentile of training errors.
    """
    name = "LSTM Autoencoder"

    def __init__(self):
        self._scaler    = StandardScaler()
        self._model     = None
        self._threshold = None
        self._seq_len   = LSTM_SEQ_LEN

    def fit(self, X):
        if len(X) < self._seq_len + 10:
            raise ValueError(f"Need ≥{self._seq_len+10} samples; got {len(X)}")
        Xn = self._scaler.fit_transform(X).astype(np.float32)
        Xs = _make_seqs(Xn, self._seq_len)
        self._model = _build_ae(Xn.shape[1], self._seq_len)
        self._model.fit(Xs, Xs, epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH,
                        validation_split=0.1, verbose=0,
                        callbacks=[kcb.EarlyStopping(patience=4,
                                   restore_best_weights=True, verbose=0)])
        self._threshold = float(np.percentile(_rec_err(self._model, Xs), LSTM_THR_PCT))
        return self

    def score(self, X):
        Xn  = self._scaler.transform(X.astype(np.float32))
        Xs  = _make_seqs(Xn, self._seq_len)
        err = _rec_err(self._model, Xs)
        return np.concatenate([np.full(self._seq_len-1, err.mean()), err])

    def predict(self, X):
        return (self.score(X) > self._threshold).astype(int)


# ── Factory ───────────────────────────────────────────────────────────
def get_model(name):
    """Instantiate an anomaly model by name (unfitted)."""
    registry = {
        "Isolation Forest" : IsolationForestModel,
        "One-Class SVM"    : OneClassSVMModel,
        "LSTM Autoencoder" : LSTMAutoencoderModel,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(registry)}")
    return registry[name]()
