"""
main.py — DriftGuard Master Orchestration Script

Usage:
    python main.py                          # synthetic data, all models + PDF
    python main.py --csv path/to/data.csv  # real Kaggle CSV
    python main.py --no-pdf                # skip PDF (faster)
    python main.py --models "Isolation Forest" "One-Class SVM"
"""
import os, sys, time, argparse, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import OUT_DIR, N_SEASONS, SAMPLES_SEASON, FEATURES, RETRAIN_LIMIT, SEED, ANOMALY_MODELS
from data.loader import make_synthetic_stream, load_csv, get_init_train, stream_arrays
from drift.detector import MultivariateDriftSignal, run_all_detectors
from evaluation.metrics import run_experiment, summarise_results, overhead_benchmark
from visualization.figures import generate_all_figures
from report.pdf_report import build_pdf

np.random.seed(SEED)

def banner(msg): print(f"\n{'═'*66}\n  {msg}\n{'═'*66}")
def step(n, msg): print(f"\n[{n}/9] {msg} …")

def parse_args():
    p = argparse.ArgumentParser(description="DriftGuard Pipeline")
    p.add_argument("--csv", default=None)
    p.add_argument("--no-pdf", action="store_true")
    p.add_argument("--models", nargs="+", default=ANOMALY_MODELS)
    return p.parse_args()

def main():
    t0   = time.time()
    args = parse_args()
    banner("DriftGuard — Agricultural IoT Anomaly Detection Pipeline")
    print(f"  Output : {OUT_DIR}\n  Models : {args.models}")

    step(1, "Data")
    df = load_csv(args.csv) if (args.csv and os.path.exists(args.csv)) else make_synthetic_stream()
    X_all, y_all, seas_all = stream_arrays(df)
    X_train_init = get_init_train(df)
    TRUE_BOUNDS  = [SAMPLES_SEASON*i for i in range(1, N_SEASONS)]
    print(f"  {len(df):,} samples | {N_SEASONS} seasons | {y_all.sum()} anomalies ({y_all.mean()*100:.1f}%)")

    step(2, "Drift signal")
    sig = MultivariateDriftSignal().fit(X_train_init)
    signal_all = sig.transform(X_all)

    step(3, "Drift detectors")
    drift_info = run_all_detectors(signal_all, TRUE_BOUNDS)

    step(4, "Model experiments")
    results = {m: run_experiment(m, X_all, y_all, seas_all, X_train_init) for m in args.models}

    step(5, "Overhead benchmark")
    overhead = overhead_benchmark(X_all[:RETRAIN_LIMIT].astype("float32"), args.models)

    step(6, "Figures")
    figs = generate_all_figures(df, signal_all, TRUE_BOUNDS, drift_info,
                                results, overhead, SAMPLES_SEASON, N_SEASONS)

    step(7, "Results CSV")
    rdf = pd.DataFrame(summarise_results(results))
    rdf.to_csv(f"{OUT_DIR}/results_table.csv", index=False)
    print(rdf.to_string(index=False))

    if not args.no_pdf:
        step(8, "PDF report")
        build_pdf(results, drift_info, overhead, figs)
    else:
        step(8, "PDF skipped")

    banner(f"Done in {time.time()-t0:.0f}s")
    print(f"\n  Output: {OUT_DIR}")
    for f in sorted(os.listdir(OUT_DIR)):
        print(f"  {f:50s}  {os.path.getsize(f'{OUT_DIR}/{f}')/1024:7.1f} KB")
    print("\n  Results:")
    for mname, res in results.items():
        sf = np.mean(res["sF1"]); af = np.mean(res["aF1"])
        print(f"  {mname:22s}  Static={sf:.3f}  Adaptive={af:.3f}  Δ={af-sf:+.3f}")

if __name__ == "__main__":
    main()
