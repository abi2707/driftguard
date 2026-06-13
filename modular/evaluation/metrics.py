"""
evaluation/metrics.py — Evaluation & metrics
Window-based evaluation, full static-vs-adaptive experiment loop,
retraining overhead benchmark.
"""
import time
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from river import drift as rdrift

from config import (WINDOW_SIZE, RETRAIN_LIMIT, SAMPLES_SEASON,
                    LSTM_SEQ_LEN, PH_MIN_INST, PH_DELTA, PH_ALPHA)
from models.anomaly_models import get_model


# ── Window evaluation ─────────────────────────────────────────────────
def evaluate_window(model, X_win, y_win):
    """
    Evaluate a fitted model on one evaluation window.

    Returns: (f1, precision, recall, predictions_array)
    """
    min_len = max(LSTM_SEQ_LEN + 5, 10)
    if len(X_win) < min_len:
        return 0., 0., 0., np.zeros(len(y_win), dtype=int)

    pred = model.predict(X_win)
    # Align lengths (LSTM pads first seq_len-1 samples)
    if len(pred) != len(y_win):
        n = min(len(pred), len(y_win))
        pred = pred[:n]; y_win = y_win[:n]

    if y_win.sum() == 0:
        return 0., 0., float(pred.sum()==0), pred

    return (f1_score(y_win, pred, zero_division=0),
            precision_score(y_win, pred, zero_division=0),
            recall_score(y_win, pred, zero_division=0), pred)


def _shift_score(X_win, ref_mean, ref_std):
    """Normalised multivariate mean-shift score for Page-Hinkley trigger."""
    return float(np.mean(np.abs(X_win.mean(axis=0) - ref_mean) / ref_std))


# ── Full experiment loop ──────────────────────────────────────────────
def run_experiment(model_name, X_all, y_all, seas_all, X_train_init):
    """
    Run the static-vs-adaptive experiment for one anomaly model.

    Algorithm:
      1. Fit STATIC and ADAPTIVE models on season-0 normal data.
      2. For each evaluation window (season 1 onward):
         a. Evaluate STATIC (never changes).
         b. Compute window drift score → Page-Hinkley detector.
         c. If drift detected: retrain ADAPTIVE on recent buffer.
         d. Evaluate ADAPTIVE.
      3. Return per-window metrics and retrain events.

    Returns dict with keys:
        sF1, sP, sR, aF1, aP, aR — lists of per-window metrics
        win_seas, retrain_t, init_ms, n_win
        ytrue, spred, apred — flattened for confusion matrix
    """
    print(f"\n  ── {model_name} ──")
    EVAL_START = SAMPLES_SEASON
    N_WIN      = (len(X_all) - EVAL_START) // WINDOW_SIZE

    # Initial training
    t0 = time.time()
    m_static   = get_model(model_name).fit(X_train_init)
    m_adaptive = get_model(model_name).fit(X_train_init)
    init_ms    = (time.time()-t0)*1000

    # Reference distribution for PH drift trigger
    ref_mean = m_adaptive._scaler.mean_.copy()
    ref_std  = np.sqrt(m_adaptive._scaler.var_) + 1e-9

    ph  = rdrift.PageHinkley(min_instances=PH_MIN_INST, delta=PH_DELTA,
                              threshold=5, alpha=PH_ALPHA)
    buf = list(X_train_init[-RETRAIN_LIMIT:])

    sF1,sP,sR, aF1,aP,aR = [],[],[],[],[],[]
    win_seas, retrain_t   = [], []
    ytrue, spred, apred   = [], [], []

    for w in range(N_WIN):
        s   = EVAL_START + w*WINDOW_SIZE
        e   = s + WINDOW_SIZE
        Xw  = X_all[s:e]; yw = y_all[s:e]
        win_seas.append(int(seas_all[s]))

        # Evaluate static
        f,p,r,sp = evaluate_window(m_static, Xw, yw)
        sF1.append(f); sP.append(p); sR.append(r)
        ytrue.extend(yw.tolist()); spred.extend(sp.tolist())

        # Drift detection
        ph.update(_shift_score(Xw, ref_mean, ref_std))
        if ph.drift_detected and len(buf) >= max(LSTM_SEQ_LEN*3, 30):
            retrain_t.append(w)
            Xr = np.array(buf[-RETRAIN_LIMIT:], dtype=np.float32)
            try:
                m_adaptive = get_model(model_name).fit(Xr)
                ref_mean   = m_adaptive._scaler.mean_.copy()
                ref_std    = np.sqrt(m_adaptive._scaler.var_) + 1e-9
                buf        = buf[-int(RETRAIN_LIMIT*0.4):]
            except Exception as ex:
                print(f"    [warn] retraining failed at w={w}: {ex}")

        # Buffer normal samples
        buf.extend(Xw[yw==0].tolist())
        if len(buf) > RETRAIN_LIMIT*5: buf = buf[-RETRAIN_LIMIT:]

        # Evaluate adaptive
        f,p,r,ap = evaluate_window(m_adaptive, Xw, yw)
        aF1.append(f); aP.append(p); aR.append(r)
        apred.extend(ap.tolist())

    sf, af = np.mean(sF1), np.mean(aF1)
    print(f"  Static  : F1={sf:.3f}  Pre={np.mean(sP):.3f}  Rec={np.mean(sR):.3f}")
    print(f"  Adaptive: F1={af:.3f}  Pre={np.mean(aP):.3f}  Rec={np.mean(aR):.3f}")
    print(f"  ΔF1={af-sf:+.3f}  Retrains={len(retrain_t)}  Init={init_ms:.0f}ms")

    return dict(sF1=sF1,sP=sP,sR=sR, aF1=aF1,aP=aP,aR=aR,
                win_seas=win_seas, retrain_t=retrain_t,
                init_ms=init_ms, n_win=N_WIN,
                ytrue=ytrue, spred=spred, apred=apred)


# ── Aggregate summary ─────────────────────────────────────────────────
def summarise_results(results):
    """Convert results dict → list of summary row dicts (for CSV)."""
    rows = []
    for mname, res in results.items():
        for variant,fk,pk,rk in [("Static","sF1","sP","sR"),
                                   ("Adaptive","aF1","aP","aR")]:
            rows.append({
                "Model":mname, "Variant":variant,
                "Mean_F1":round(float(np.mean(res[fk])),4),
                "Std_F1": round(float(np.std(res[fk])),4),
                "Mean_Pre":round(float(np.mean(res[pk])),4),
                "Mean_Rec":round(float(np.mean(res[rk])),4),
                "Retrains":len(res["retrain_t"]) if variant=="Adaptive" else "—",
                "Init_ms":round(res["init_ms"],1),
            })
    return rows


# ── Overhead benchmark ────────────────────────────────────────────────
def overhead_benchmark(X_bench, model_names, reps=4):
    """
    Measure retraining wall-clock time (ms) per model.
    Returns dict keyed by model name → {mean, std}
    """
    overhead = {}
    for mname in model_names:
        n_reps = 2 if mname=="LSTM Autoencoder" else reps
        times  = []
        for _ in range(n_reps):
            t0 = time.time()
            get_model(mname).fit(X_bench)
            times.append((time.time()-t0)*1000)
        overhead[mname] = dict(mean=float(np.mean(times)), std=float(np.std(times)))
        print(f"  {mname:22s}: {np.mean(times):8.1f} ± {np.std(times):.1f} ms")
    return overhead
