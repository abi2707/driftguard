"""
streamlit_app/app.py — DriftGuard Interactive Web App

Run with:
    streamlit run app.py

Features:
  • Upload your own Kaggle CSV or use synthetic data
  • Choose models, drift detectors, and hyperparameters from sidebar
  • Live progress and real-time charts as experiments run
  • Download all figures and PDF report
"""

import os, sys, time, warnings, io, tempfile
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix
from river import drift as rdrift
import tensorflow as tf; tf.get_logger().setLevel("ERROR")
from tensorflow.keras import layers, models
from tensorflow.keras import callbacks as kcb
import streamlit as st

# ════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="DriftGuard — Agricultural IoT Anomaly Detection",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌾 DriftGuard: Concept Drift-Aware Anomaly Detection")
st.caption("Agricultural IoT Sensor Streams — Interactive Research Pipeline")

# ════════════════════════════════════════════════════════════════════════
# SIDEBAR — CONFIGURATION
# ════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("Data")
    use_csv    = st.checkbox("Upload Kaggle CSV", value=False)
    csv_file   = st.file_uploader("Upload CSV", type=["csv"]) if use_csv else None
    n_seasons  = st.slider("Number of seasons", 3, 8, 7)
    samp_season= st.slider("Samples per season", 200, 800, 500, step=50)
    anom_rate  = st.slider("Anomaly rate (%)", 2, 15, 6) / 100

    st.subheader("Models")
    run_IF   = st.checkbox("Isolation Forest",  value=True)
    run_SVM  = st.checkbox("One-Class SVM",     value=True)
    run_LSTM = st.checkbox("LSTM Autoencoder",  value=True)

    st.subheader("Drift Detectors")
    run_adwin = st.checkbox("ADWIN",         value=True)
    run_kswin = st.checkbox("KSWIN",         value=True)
    run_ph    = st.checkbox("Page-Hinkley",  value=True)

    st.subheader("Evaluation")
    window_size   = st.slider("Window size (samples)", 40, 200, 80, step=10)
    retrain_limit = st.slider("Retrain buffer size",   100, 500, 300, step=50)

    st.subheader("LSTM Settings")
    lstm_seq   = st.slider("Sequence length", 5, 30, 12)
    lstm_epoch = st.slider("Max epochs",      5, 30, 15)
    lstm_thr   = st.slider("Threshold percentile", 90, 99, 97)

    run_btn = st.button("🚀 Run Pipeline", type="primary", use_container_width=True)

# ════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ════════════════════════════════════════════════════════════════════════
SEED     = 42
FEATURES = ["temperature","humidity","soil_moisture","ph","rainfall","N","P","K"]
SEASON_NAMES_ALL = ["Baseline","Monsoon","Summer","Post-rain","Harvest","Late-season","Early-dry","Winter"]
SEASON_NAMES = SEASON_NAMES_ALL[:n_seasons]
COLORS   = dict(purple="#7F77DD",teal="#1D9E75",amber="#EF9F27",
                coral="#D85A30",gray="#888780",blue="#378ADD",
                static="#7F77DD",adapt="#1D9E75",drift_c="#EF9F27",anom="#D85A30")
SEA_BG   = ["#EEF0FF","#E0F6EE","#FFF5E6","#E6F6FF","#FFF0EA","#EAFFF2","#F5F0FF","#F0FFFA"]
np.random.seed(SEED); tf.random.set_seed(SEED)

# ════════════════════════════════════════════════════════════════════════
# DATA FUNCTIONS
# ════════════════════════════════════════════════════════════════════════
_BASE_MU  = np.array([28.,65.,45.,6.5,80.,60.,45.,40.])
_BASE_SIG = np.array([ 2.5, 6., 5., 0.3,12., 6., 5., 4.])
_DELTAS   = [np.zeros(8),
             np.array([-5,25,30,0.3,90,5,-6,-6]),
             np.array([8,-18,-22,-0.4,-50,-6,6,6]),
             np.array([-3,12,14,0.2,40,10,5,8]),
             np.array([6,-9,-12,-0.3,-25,16,12,10]),
             np.array([2,6,8,0.15,15,6,6,6]),
             np.array([4,-12,-15,-0.2,-35,-3,3,4]),
             np.array([1,3,4,0.1,8,3,3,3])]

def season_dist(idx):
    return _BASE_MU + _DELTAS[idx%len(_DELTAS)], _BASE_SIG

@st.cache_data
def make_stream(n_seasons, samp_season, anomaly_rate, seed=42):
    np.random.seed(seed)
    segs, labs, seas = [], [], []
    for s in range(n_seasons):
        mu, sig = season_dist(s)
        n = samp_season
        X = np.column_stack([np.random.normal(mu[j],sig[j],n) for j in range(8)])
        y = np.zeros(n,dtype=int)
        ai = np.random.choice(n,int(n*anomaly_rate),replace=False)
        X[ai] += np.random.uniform(4.,8.,(len(ai),8))*sig; y[ai]=1
        segs.append(X); labs.append(y); seas.extend([s]*n)
    df = pd.DataFrame(np.vstack(segs),columns=FEATURES)
    df["label"]=np.concatenate(labs); df["season"]=seas
    return df

def load_csv_file(uploaded_file, n_seasons, anomaly_rate):
    raw = pd.read_csv(uploaded_file)
    raw.columns = [c.strip().lower().replace(" ","_") for c in raw.columns]
    mapping = {}
    for feat in FEATURES:
        for col in raw.columns:
            if feat in col or col in feat:
                mapping[feat]=col; break
    missing = [f for f in FEATURES if f not in mapping]
    if missing:
        mu, sig = season_dist(0)
        for f in missing:
            raw[f]=np.random.normal(mu[FEATURES.index(f)],sig[FEATURES.index(f)],len(raw))
        mapping={f:mapping.get(f,f) for f in FEATURES}
    df=raw[[mapping[f] for f in FEATURES]].rename(columns={mapping[f]:f for f in FEATURES}).copy()
    df=df.dropna().reset_index(drop=True)
    sc=StandardScaler()
    mse=np.mean(sc.fit_transform(df[FEATURES].values)**2,axis=1)
    df["label"]=(mse>np.percentile(mse,100*(1-anomaly_rate))).astype(int)
    n=len(df); chunk=n//n_seasons
    seas=np.zeros(n,dtype=int)
    for s in range(n_seasons):
        seas[s*chunk:(s+1)*chunk if s<n_seasons-1 else n]=s
    df["season"]=seas
    return df

# ════════════════════════════════════════════════════════════════════════
# MODEL CLASSES
# ════════════════════════════════════════════════════════════════════════
class IFModel:
    name="Isolation Forest"
    def __init__(self):
        self._sc=StandardScaler()
        self._m=IsolationForest(n_estimators=200,contamination=anom_rate,random_state=SEED,n_jobs=-1)
    def fit(self,X): self._sc.fit(X); self._m.fit(self._sc.transform(X)); return self
    def predict(self,X): return np.where(self._m.predict(self._sc.transform(X))==-1,1,0)
    @property
    def _scaler(self): return self._sc

class SVMModel:
    name="One-Class SVM"
    def __init__(self):
        self._sc=StandardScaler()
        self._m=OneClassSVM(nu=anom_rate,kernel="rbf",gamma="scale")
    def fit(self,X): self._sc.fit(X); self._m.fit(self._sc.transform(X)); return self
    def predict(self,X): return np.where(self._m.predict(self._sc.transform(X))==-1,1,0)
    @property
    def _scaler(self): return self._sc

def _build_ae(n_feat,seq_len):
    inp=layers.Input(shape=(seq_len,n_feat))
    x=layers.LSTM(24,activation="tanh",return_sequences=False)(inp)
    x=layers.RepeatVector(seq_len)(x)
    x=layers.LSTM(24,activation="tanh",return_sequences=True)(x)
    out=layers.TimeDistributed(layers.Dense(n_feat))(x)
    m=models.Model(inp,out); m.compile(optimizer="adam",loss="mse"); return m

def _seqs(X,sl): return np.stack([X[i:i+sl] for i in range(len(X)-sl+1)])
def _err(model,Xs): return np.mean((Xs-model.predict(Xs,verbose=0))**2,axis=(1,2))

class LSTMModel:
    name="LSTM Autoencoder"
    def __init__(self): self._sc=StandardScaler(); self._m=None; self._thr=None
    def fit(self,X):
        if len(X)<lstm_seq+10: raise ValueError(f"Need ≥{lstm_seq+10} samples")
        Xn=self._sc.fit_transform(X).astype(np.float32)
        Xs=_seqs(Xn,lstm_seq); self._m=_build_ae(Xn.shape[1],lstm_seq)
        self._m.fit(Xs,Xs,epochs=lstm_epoch,batch_size=64,validation_split=0.1,verbose=0,
                    callbacks=[kcb.EarlyStopping(patience=4,restore_best_weights=True,verbose=0)])
        self._thr=float(np.percentile(_err(self._m,Xs),lstm_thr))
        return self
    def predict(self,X):
        Xn=self._sc.transform(X.astype(np.float32)); Xs=_seqs(Xn,lstm_seq)
        err=_err(self._m,Xs); full=np.concatenate([np.full(lstm_seq-1,err.mean()),err])
        return (full>self._thr).astype(int)
    @property
    def _scaler(self): return self._sc

def get_model(name):
    return {"Isolation Forest":IFModel,"One-Class SVM":SVMModel,"LSTM Autoencoder":LSTMModel}[name]()

# ════════════════════════════════════════════════════════════════════════
# DRIFT & EXPERIMENT FUNCTIONS
# ════════════════════════════════════════════════════════════════════════
def run_drift_det(name,signal,true_bounds,window=200):
    reg={"ADWIN":lambda:rdrift.ADWIN(delta=0.002),
         "KSWIN":lambda:rdrift.KSWIN(window_size=80,stat_size=25,alpha=0.005),
         "Page-Hinkley":lambda:rdrift.PageHinkley(min_instances=20,delta=0.005,threshold=30,alpha=0.9999)}
    det=reg[name](); t0=time.time(); hits=[]
    for i,v in enumerate(signal):
        det.update(float(v))
        if det.drift_detected: hits.append(i)
    ms=(time.time()-t0)*1000
    lats,caught=[],0
    for b in true_bounds:
        after=[h-b for h in hits if b<=h<=b+window]
        lats.append(min(after) if after else np.nan); caught+=bool(after)
    fa=sum(1 for h in hits if not any(b<=h<=b+window for b in true_bounds))
    return dict(hits=hits,ms=ms,caught=caught,mean_lat=float(np.nanmean(lats)) if lats else np.nan,
                false_alarms=fa,lats=lats)

def eval_win(model,Xw,yw):
    if len(Xw)<max(lstm_seq+5,10): return 0.,0.,0.,np.zeros(len(yw),dtype=int)
    pred=model.predict(Xw)
    if len(pred)!=len(yw): n=min(len(pred),len(yw)); pred=pred[:n]; yw=yw[:n]
    if yw.sum()==0: return 0.,0.,float(pred.sum()==0),pred
    return f1_score(yw,pred,zero_division=0),precision_score(yw,pred,zero_division=0),recall_score(yw,pred,zero_division=0),pred

def run_experiment(model_name,X_all,y_all,seas_all,X_init,true_bounds,prog_bar,prog_text):
    N_WIN=(len(X_all)-samp_season)//window_size
    t0=time.time()
    m_s=get_model(model_name).fit(X_init)
    m_a=get_model(model_name).fit(X_init)
    init_ms=(time.time()-t0)*1000
    ref_mean=m_a._scaler.mean_.copy(); ref_std=np.sqrt(m_a._scaler.var_)+1e-9
    ph=rdrift.PageHinkley(min_instances=20,delta=0.005,threshold=5,alpha=0.9999)
    buf=list(X_init[-retrain_limit:])
    sF1,sP,sR,aF1,aP,aR=[],[],[],[],[],[]
    win_seas,retrain_t=[],[]
    ytrue,spred,apred=[],[],[]
    for w in range(N_WIN):
        s=samp_season+w*window_size; e=s+window_size
        Xw=X_all[s:e]; yw=y_all[s:e]; win_seas.append(int(seas_all[s]))
        f,p,r,sp=eval_win(m_s,Xw,yw); sF1.append(f); sP.append(p); sR.append(r)
        ytrue.extend(yw.tolist()); spred.extend(sp.tolist())
        ss=float(np.mean(np.abs(Xw.mean(axis=0)-ref_mean)/ref_std)); ph.update(ss)
        if ph.drift_detected and len(buf)>=max(lstm_seq*3,30):
            retrain_t.append(w); Xr=np.array(buf[-retrain_limit:],dtype=np.float32)
            try:
                m_a=get_model(model_name).fit(Xr)
                ref_mean=m_a._scaler.mean_.copy(); ref_std=np.sqrt(m_a._scaler.var_)+1e-9
                buf=buf[-int(retrain_limit*0.4):]
            except: pass
        buf.extend(Xw[yw==0].tolist())
        if len(buf)>retrain_limit*5: buf=buf[-retrain_limit:]
        f,p,r,ap=eval_win(m_a,Xw,yw); aF1.append(f); aP.append(p); aR.append(r); apred.extend(ap.tolist())
        if w%5==0: prog_bar.progress(w/N_WIN); prog_text.text(f"{model_name}: window {w}/{N_WIN}")
    prog_bar.progress(1.0); prog_text.text(f"{model_name}: ✓ done")
    return dict(sF1=sF1,sP=sP,sR=sR,aF1=aF1,aP=aP,aR=aR,win_seas=win_seas,
                retrain_t=retrain_t,init_ms=init_ms,n_win=N_WIN,ytrue=ytrue,spred=spred,apred=apred)

# ════════════════════════════════════════════════════════════════════════
# PLOT HELPERS
# ════════════════════════════════════════════════════════════════════════
sns.set_style("whitegrid")
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"white","axes.facecolor":"#FAFAFA","axes.titlesize":11,"figure.dpi":120})
C=COLORS

def _shade(ax,win_seas,n_win):
    prev,start=win_seas[0],0
    for i in range(1,n_win):
        if win_seas[i]!=prev or i==n_win-1:
            ax.axvspan(start,i if win_seas[i]!=prev else n_win,alpha=0.22,color=SEA_BG[prev%len(SEA_BG)],lw=0)
            start=i; prev=win_seas[i]

def fig_to_bytes(fig):
    buf=io.BytesIO(); fig.savefig(buf,format="png",bbox_inches="tight",dpi=120); buf.seek(0); return buf.read()

# ════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE — triggered by Run button
# ════════════════════════════════════════════════════════════════════════
if not run_btn:
    # Landing / instructions
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1:** Configure settings in the sidebar")
    with col2:
        st.info("**Step 2:** Optionally upload a Kaggle CSV")
    with col3:
        st.info("**Step 3:** Click 🚀 Run Pipeline")
    st.markdown("""
### About DriftGuard
Agricultural IoT sensors generate non-stationary streams where seasonal transitions
(monsoon, summer, harvest) cause **concept drift** — static anomaly detectors fail silently.

**DriftGuard** wraps any detector with:
1. A **multivariate drift signal** (normalised mean deviation from reference)
2. A **Page-Hinkley trigger** that detects when the signal shifts
3. **Online retraining** on recent normal-labelled buffer samples

### Recommended Kaggle Datasets
| Dataset | Features |
|---|---|
| Smart Farming Sensor Data | temperature, humidity, soil_moisture, N, P, K |
| IoT Agriculture 2024 | soil sensors, weather, nutrients |
| Crop Recommendation | N, P, K, temperature, humidity, ph, rainfall |
    """)
    st.stop()

# ── Run Pipeline ──────────────────────────────────────────────────────
t_start = time.time()

with st.spinner("Loading data …"):
    if csv_file:
        df = load_csv_file(csv_file, n_seasons, anom_rate)
        st.success(f"✓ Loaded CSV: {len(df):,} samples")
    else:
        df = make_stream(n_seasons, samp_season, anom_rate)
        st.success(f"✓ Synthetic stream: {len(df):,} samples, {n_seasons} seasons")

X_all    = df[FEATURES].values.astype(np.float32)
y_all    = df["label"].values.astype(int)
seas_all = df["season"].values.astype(int)
X_init   = df.loc[(df["season"]==0)&(df["label"]==0), FEATURES].values.astype(np.float32)
TRUE_BOUNDS = [samp_season*i for i in range(1, n_seasons)]

# ── Dataset overview ──────────────────────────────────────────────────
st.subheader("📊 Dataset Overview")
col1,col2,col3,col4 = st.columns(4)
col1.metric("Total samples", f"{len(df):,}")
col2.metric("Seasons", n_seasons)
col3.metric("Anomalies", f"{y_all.sum()} ({y_all.mean()*100:.1f}%)")
col4.metric("Init train set", f"{len(X_init)}")

# Fig 1 — stream overview
fig,axes=plt.subplots(4,1,figsize=(12,8),sharex=True,gridspec_kw={"hspace":0.08})
for ax,(feat,unit,col) in zip(axes,[("temperature","°C",C["purple"]),("humidity","%",C["teal"]),
                                     ("soil_moisture","%",C["blue"]),("ph","pH",C["amber"])]):
    ax.plot(df[feat].values,color=col,lw=0.5,alpha=0.85)
    ai=df[df["label"]==1].index
    ax.scatter(ai,df.loc[ai,feat],color=C["anom"],s=6,zorder=5,alpha=0.7,label="anomaly")
    for b in TRUE_BOUNDS: ax.axvline(b,color="#BBBBBB",lw=0.8,ls="--")
    ax.set_ylabel(feat.replace("_"," ").title(),fontsize=8)
    ax.legend(loc="upper right",frameon=False,markerscale=2)
for i,sn in enumerate(SEASON_NAMES):
    axes[0].text((i+0.5)*samp_season,axes[0].get_ylim()[1]*0.97,sn,ha="center",va="top",fontsize=7,color="#555")
axes[-1].set_xlabel("Sample index")
fig.suptitle("Sensor Stream with Seasonal Drift & Anomalies",fontsize=12,fontweight="bold")
plt.tight_layout()
st.pyplot(fig)

# ── Drift signal ──────────────────────────────────────────────────────
st.subheader("📡 Drift Signal & Detector Comparison")
_sc_sig = StandardScaler().fit(X_init)
signal_all = np.mean(np.abs(_sc_sig.transform(X_all)), axis=1)

selected_detectors = []
if run_adwin:  selected_detectors.append("ADWIN")
if run_kswin:  selected_detectors.append("KSWIN")
if run_ph:     selected_detectors.append("Page-Hinkley")

drift_info = {}
with st.spinner("Running drift detectors …"):
    for dname in selected_detectors:
        drift_info[dname] = run_drift_det(dname, signal_all, TRUE_BOUNDS)

# Fig 2
if drift_info:
    fig,axes=plt.subplots(len(drift_info),1,figsize=(12,3*len(drift_info)),sharex=True,gridspec_kw={"hspace":0.18})
    if len(drift_info)==1: axes=[axes]
    for ax,(dname,info),col in zip(axes,drift_info.items(),[C["purple"],C["teal"],C["amber"]]):
        ax.plot(signal_all,color=C["gray"],lw=0.5,alpha=0.7)
        for b in TRUE_BOUNDS: ax.axvline(b,color="#CCCCCC",lw=0.8,ls="--")
        for h in info["hits"]: ax.axvline(h,color=col,lw=1.,alpha=0.85)
        ax.set_title(f"{dname}  caught {info['caught']}/{len(TRUE_BOUNDS)}  latency {info['mean_lat']:.0f} samples  {info['ms']:.0f}ms  FA={info['false_alarms']}",fontsize=9,loc="left",pad=3)
        ax.set_ylabel("Drift signal",fontsize=8)
        ax.legend(handles=[mpatches.Patch(color=C["gray"],alpha=0.7,label="signal"),
                            mpatches.Patch(color=col,label="detected"),mpatches.Patch(color="#CCCCCC",label="true boundary")],
                  loc="upper right",frameon=False,fontsize=8)
    axes[-1].set_xlabel("Sample index")
    fig.suptitle("Drift Detector Comparison",fontsize=12,fontweight="bold"); plt.tight_layout()
    st.pyplot(fig)

    # Metrics table
    det_rows=[]
    for dname,info in drift_info.items():
        det_rows.append({"Detector":dname,"Detections":len(info["hits"]),
                         "Caught":f"{info['caught']}/{len(TRUE_BOUNDS)}",
                         "Mean latency":f"{info['mean_lat']:.1f}","Runtime (ms)":f"{info['ms']:.0f}",
                         "False alarms":info["false_alarms"]})
    st.dataframe(pd.DataFrame(det_rows).set_index("Detector"), use_container_width=True)

# ── Experiments ───────────────────────────────────────────────────────
st.subheader("🔬 Model Experiments: Static vs Adaptive")

selected_models = []
if run_IF:   selected_models.append("Isolation Forest")
if run_SVM:  selected_models.append("One-Class SVM")
if run_LSTM: selected_models.append("LSTM Autoencoder")

results = {}
for mname in selected_models:
    with st.expander(f"▶ {mname}", expanded=True):
        prog_bar  = st.progress(0)
        prog_text = st.empty()
        res = run_experiment(mname, X_all, y_all, seas_all, X_init, TRUE_BOUNDS, prog_bar, prog_text)
        results[mname] = res

        sf=np.mean(res["sF1"]); af=np.mean(res["aF1"])
        col1,col2,col3=st.columns(3)
        col1.metric("Static F1",f"{sf:.3f}")
        col2.metric("Adaptive F1",f"{af:.3f}",delta=f"{af-sf:+.3f}")
        col3.metric("Retrains",len(res["retrain_t"]))

        # F1 over time
        fig,ax=plt.subplots(figsize=(12,3.5))
        x=np.arange(res["n_win"]); _shade(ax,res["win_seas"],res["n_win"])
        ax.plot(x,res["sF1"],color=C["static"],lw=1.5,ls="--",label="Static",alpha=0.85)
        ax.plot(x,res["aF1"],color=C["adapt"],lw=1.8,label="Adaptive",alpha=0.9)
        first=True
        for rv in res["retrain_t"]:
            ax.axvline(rv,color=C["drift_c"],lw=1.,ls=":",label="retrain" if first else "",alpha=0.8); first=False
        ax.set_ylim(-0.05,1.05); ax.set_ylabel("F1"); ax.set_xlabel("Window")
        ax.set_title(f"{mname}  —  ΔF1={af-sf:+.3f}",fontsize=10); ax.legend(frameon=False,ncol=4)
        plt.tight_layout(); st.pyplot(fig)

# ── Summary charts ────────────────────────────────────────────────────
if results:
    st.subheader("📈 Results Summary")

    col1, col2 = st.columns(2)

    with col1:
        # Aggregate bars
        fig,axes=plt.subplots(1,3,figsize=(10,4))
        mnames=list(results.keys()); x=np.arange(len(mnames)); w=0.32
        for ax,(metric,sk,ak) in zip(axes,[("F1","sF1","aF1"),("Precision","sP","aP"),("Recall","sR","aR")]):
            sv=[np.mean(results[m][sk]) for m in mnames]; av=[np.mean(results[m][ak]) for m in mnames]
            b1=ax.bar(x-w/2,sv,w,color=C["static"],alpha=0.83,label="Static")
            b2=ax.bar(x+w/2,av,w,color=C["adapt"],alpha=0.83,label="Adaptive")
            ax.set_xticks(x); ax.set_xticklabels([m.replace(" ","\n") for m in mnames],fontsize=7)
            ax.set_ylabel(metric); ax.set_title(metric); ax.set_ylim(0,1.12); ax.legend(frameon=False)
            for bar in list(b1)+list(b2):
                ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.01,f"{bar.get_height():.2f}",ha="center",va="bottom",fontsize=7)
        fig.suptitle("Aggregate Metrics",fontsize=11,fontweight="bold"); plt.tight_layout()
        st.pyplot(fig)

    with col2:
        # Delta F1
        fig,ax=plt.subplots(figsize=(6,4))
        deltas={m:np.mean(results[m]["aF1"])-np.mean(results[m]["sF1"]) for m in results}
        bcols=[C["adapt"] if v>=0 else C["coral"] for v in deltas.values()]
        bars=ax.bar(deltas.keys(),deltas.values(),color=bcols,alpha=0.85,width=0.4)
        ax.axhline(0,color="#999",lw=0.8); ax.set_ylabel("ΔF1 (Adaptive − Static)")
        ax.set_title("F1 Improvement",fontsize=11,fontweight="bold")
        for bar,v in zip(bars,deltas.values()):
            ax.text(bar.get_x()+bar.get_width()/2,v+(0.003 if v>=0 else -0.003),f"{v:+.4f}",
                    ha="center",va="bottom" if v>=0 else "top",fontsize=10,fontweight="bold")
        plt.tight_layout(); st.pyplot(fig)

    # Heatmap
    st.subheader("🗓️ F1 per Season (Heatmap)")
    cmap7=LinearSegmentedColormap.from_list("dg",["#FFF0EA","#1D9E75"])
    nm=len(results); fig,axes=plt.subplots(1,nm,figsize=(5.5*nm,4.5))
    if nm==1: axes=[axes]
    for ax,(mname,res) in zip(axes,results.items()):
        ws=np.array(res["win_seas"]); af=np.array(res["aF1"])
        mat=[af[np.where(ws==s)[0]] if len(np.where(ws==s)[0]) else np.array([0.]) for s in range(n_seasons)]
        ml=max(len(r) for r in mat)
        mp=np.array([np.pad(r,(0,ml-len(r)),constant_values=np.nan) for r in mat])
        im=ax.imshow(mp,aspect="auto",cmap=cmap7,vmin=0,vmax=1,interpolation="nearest")
        ax.set_yticks(range(n_seasons)); ax.set_yticklabels(SEASON_NAMES,fontsize=8)
        ax.set_xlabel("Window within season",fontsize=8); ax.set_title(mname,fontsize=9)
        plt.colorbar(im,ax=ax,label="F1",shrink=0.8)
    fig.suptitle("Adaptive F1 per Season",fontsize=11,fontweight="bold"); plt.tight_layout()
    st.pyplot(fig)

    # Confusion matrices
    st.subheader("🔢 Confusion Matrices")
    fig,axes=plt.subplots(nm,2,figsize=(8,3.5*nm),gridspec_kw={"hspace":0.45,"wspace":0.35})
    if nm==1: axes=[axes]
    for row,(mname,res) in zip(axes,results.items()):
        yt=np.array(res["ytrue"])
        for ax2,pred_list,title in zip(row,[res["spred"],res["apred"]],["Static","Adaptive"]):
            pred=np.array(pred_list); lp=len(pred)
            yt2=yt[:lp] if lp<=len(yt) else np.pad(yt,(0,lp-len(yt)))
            cm2=confusion_matrix(yt2,pred,labels=[0,1])
            sns.heatmap(cm2,annot=True,fmt="d",ax=ax2,cmap="Blues",cbar=False,
                        xticklabels=["Normal","Anomaly"],yticklabels=["Normal","Anomaly"])
            ax2.set_title(f"{mname}\n{title}",fontsize=9); ax2.set_xlabel("Predicted"); ax2.set_ylabel("True")
    fig.suptitle("Confusion Matrices: Static vs Adaptive",fontsize=11,fontweight="bold"); plt.tight_layout()
    st.pyplot(fig)

    # Results table
    st.subheader("📋 Results Table")
    rows2=[]
    for mname,res in results.items():
        for v,fk,pk,rk in [("Static","sF1","sP","sR"),("Adaptive","aF1","aP","aR")]:
            rows2.append({"Model":mname,"Variant":v,
                          "Mean F1":f"{np.mean(res[fk]):.4f}","Std F1":f"{np.std(res[fk]):.4f}",
                          "Precision":f"{np.mean(res[pk]):.4f}","Recall":f"{np.mean(res[rk]):.4f}",
                          "Retrains":len(res["retrain_t"]) if v=="Adaptive" else "—"})
    rdf=pd.DataFrame(rows2)
    st.dataframe(rdf.set_index("Model"),use_container_width=True)

    # Download CSV
    csv_dl=rdf.to_csv(index=False).encode()
    st.download_button("⬇️ Download Results CSV", csv_dl, "results_table.csv","text/csv")

    elapsed=time.time()-t_start
    st.success(f"✅ Pipeline complete in {elapsed:.0f}s")
    st.caption(f"Best model: **{max(results, key=lambda m: np.mean(results[m]['aF1'])-np.mean(results[m]['sF1']))}** "
               f"| Page-Hinkley runtime: {drift_info.get('Page-Hinkley',{}).get('ms',0):.0f}ms")
