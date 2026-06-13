"""
drift/detector.py — Drift detection module
Wrappers around River drift detectors + multivariate drift signal.

Classes: MultivariateDriftSignal, DriftDetectorWrapper
Functions: run_all_detectors()
"""
import time
import numpy as np
from sklearn.preprocessing import StandardScaler
from river import drift as rdrift
from config import (ADWIN_DELTA, KSWIN_WINDOW, KSWIN_STAT, KSWIN_ALPHA,
                    PH_MIN_INST, PH_DELTA, PH_THRESHOLD, PH_ALPHA, N_SEASONS)


class MultivariateDriftSignal:
    """
    Reduces an (N, F) sensor matrix to a scalar drift signal per sample.

        signal(t) = mean_j | (x_j(t) - mu_j) / sigma_j |

    More robust than monitoring a single feature — aggregates evidence
    across all sensor modalities.
    """
    def __init__(self):
        self._scaler = None

    def fit(self, X_ref):
        """Fit reference distribution on clean season-0 training data."""
        self._scaler = StandardScaler().fit(X_ref)
        return self

    def transform(self, X):
        """Return per-sample drift signal. Shape: (N,)"""
        return np.mean(np.abs(self._scaler.transform(X)), axis=1)

    def score_window(self, X_win):
        """Return a single drift score for a window (mean of sample signals)."""
        return float(self.transform(X_win).mean())

    def update_reference(self, X_new):
        """Re-fit reference after adaptive retraining."""
        self._scaler = StandardScaler().fit(X_new)

    @property
    def mean_(self): return self._scaler.mean_
    @property
    def std_(self):  return np.sqrt(self._scaler.var_) + 1e-9


class DriftDetectorWrapper:
    """
    Unified interface around a River drift detector.

    Supported names: "ADWIN", "KSWIN", "Page-Hinkley"

    Usage:
        det = DriftDetectorWrapper("ADWIN")
        for val in signal_stream:
            det.update(val)
            if det.drift_detected:
                trigger_retraining()
    """
    _REGISTRY = {
        "ADWIN"        : lambda: rdrift.ADWIN(delta=ADWIN_DELTA),
        "KSWIN"        : lambda: rdrift.KSWIN(window_size=KSWIN_WINDOW,
                                               stat_size=KSWIN_STAT, alpha=KSWIN_ALPHA),
        "Page-Hinkley" : lambda: rdrift.PageHinkley(min_instances=PH_MIN_INST,
                                                     delta=PH_DELTA, threshold=PH_THRESHOLD,
                                                     alpha=PH_ALPHA),
    }

    def __init__(self, name):
        if name not in self._REGISTRY:
            raise ValueError(f"Unknown detector '{name}'. Choose from {list(self._REGISTRY)}")
        self.name          = name
        self._det          = self._REGISTRY[name]()
        self.detection_idx = []
        self.n_samples     = 0

    def update(self, value):
        self._det.update(float(value))
        self.n_samples += 1
        if self._det.drift_detected:
            self.detection_idx.append(self.n_samples - 1)

    @property
    def drift_detected(self): return self._det.drift_detected

    def reset(self):
        self._det      = self._REGISTRY[self.name]()
        self.n_samples = 0


def _detection_stats(hits, true_bounds, window=200):
    lats, caught = [], 0
    for b in true_bounds:
        after = [h-b for h in hits if b <= h <= b+window]
        lats.append(min(after) if after else np.nan); caught += bool(after)
    return lats, caught, float(np.nanmean(lats)) if lats else np.nan


def run_all_detectors(signal, true_bounds):
    """
    Run ADWIN, KSWIN, Page-Hinkley on a 1-D scalar drift signal.

    Parameters
    ----------
    signal      : np.ndarray shape (N,)
    true_bounds : list[int] — ground-truth boundary positions

    Returns
    -------
    dict keyed by detector name with keys:
        hits, ms, lats, caught, mean_lat, false_alarms
    """
    info = {}
    for name in ["ADWIN","KSWIN","Page-Hinkley"]:
        det = DriftDetectorWrapper(name)
        t0  = time.time()
        for v in signal: det.update(float(v))
        ms  = (time.time()-t0)*1000
        lats, caught, ml = _detection_stats(det.detection_idx, true_bounds)
        false_alarms = sum(1 for h in det.detection_idx
                           if not any(b <= h <= b+200 for b in true_bounds))
        info[name] = dict(hits=det.detection_idx, ms=ms, lats=lats,
                          caught=caught, mean_lat=ml, false_alarms=false_alarms)
        print(f"  {name:15s}: {len(det.detection_idx):3d} hits | caught {caught}/{len(true_bounds)} | "
              f"latency {ml:5.1f} | {ms:.0f} ms | false alarms {false_alarms}")
    return info
