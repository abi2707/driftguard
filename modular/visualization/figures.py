"""
visualization/figures.py — All 9 paper figures
fig1  Stream overview          fig2  Drift detector comparison
fig3  F1 over time (main)      fig4  Aggregate bars
fig5  Detector table           fig6  Overhead chart
fig7  F1 heatmap per season    fig8  Delta F1 bar
fig9  Confusion matrices
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from sklearn.metrics import confusion_matrix

from config import OUT_DIR, COLORS as C, SEASON_BG, SEASON_NAMES, N_SEASONS

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family":"DejaVu Sans", "axes.spines.top":False,
    "axes.spines.right":False, "axes.titlesize":11,
    "axes.labelsize":10, "xtick.labelsize":8.5, "ytick.labelsize":8.5,
    "legend.fontsize":8.5, "figure.dpi":150, "figure.facecolor":"white",
    "axes.facecolor":"#FAFAFA",
})

def _save(name):
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(); print(f"  ✓ {name}")
    return path

def _shade(ax, win_seas, n_win):
    prev, start = win_seas[0], 0
    for i in range(1, n_win):
        if win_seas[i] != prev or i == n_win-1:
            ax.axvspan(start, i if win_seas[i]!=prev else n_win,
                       alpha=0.22, color=SEASON_BG[prev%len(SEASON_BG)], lw=0)
            start=i; prev=win_seas[i]


def fig1_stream_overview(df, true_bounds, samples_season):
    """4-channel sensor stream with drift boundaries and anomaly markers."""
    fig, axes = plt.subplots(4,1,figsize=(13,8),sharex=True,gridspec_kw={"hspace":0.08})
    fig.suptitle("Figure 1 — Sensor Stream with Seasonal Drift & Anomalies",
                 fontsize=12,fontweight="bold",y=1.01)
    for ax,(feat,unit,col) in zip(axes,[
        ("temperature","°C",C["purple"]),("moisture","%",C["teal"]),
        ("soil_ec","EC",C["blue"]),("ph","pH",C["amber"])]):
        ax.plot(df[feat].values,color=col,lw=0.5,alpha=0.85)
        ai=df[df["label"]==1].index
        ax.scatter(ai,df.loc[ai,feat],color=C["anom"],s=6,zorder=5,alpha=0.7,label="anomaly")
        for b in true_bounds: ax.axvline(b,color="#BBBBBB",lw=0.8,ls="--")
        ax.set_ylabel(f"{feat.replace('_',' ').title()} ({unit})",fontsize=8)
        ax.legend(loc="upper right",frameon=False,markerscale=1.5)
    for i,sn in enumerate(SEASON_NAMES):
        axes[0].text((i+0.5)*samples_season,axes[0].get_ylim()[1]*0.97,
                     sn,ha="center",va="top",fontsize=7,color="#555")
    axes[-1].set_xlabel("Sample index",fontsize=9)
    plt.tight_layout()
    return _save("fig1_stream_overview.png")


def fig2_drift_detectors(signal, drift_info, true_bounds):
    """One subplot per detector showing detection events vs true boundaries."""
    fig,axes=plt.subplots(3,1,figsize=(13,7),sharex=True,gridspec_kw={"hspace":0.14})
    fig.suptitle("Figure 2 — Drift Detector Comparison",fontsize=12,fontweight="bold")
    for ax,(dname,info),col in zip(axes,drift_info.items(),[C["purple"],C["teal"],C["amber"]]):
        ax.plot(signal,color=C["gray"],lw=0.5,alpha=0.7)
        for b in true_bounds: ax.axvline(b,color="#CCCCCC",lw=0.8,ls="--")
        for h in info["hits"]: ax.axvline(h,color=col,lw=1.0,alpha=0.85)
        ax.set_ylabel("Norm. shift",fontsize=8)
        ax.set_title(f"{dname}  —  caught {info['caught']}/{len(true_bounds)}  |  "
                     f"latency {info['mean_lat']:.0f} samples  |  {info['ms']:.0f} ms  |  "
                     f"false alarms {info['false_alarms']}",fontsize=8.5,loc="left",pad=3)
        ax.legend(handles=[mpatches.Patch(color=C["gray"],alpha=0.7,label="signal"),
                            mpatches.Patch(color=col,label="detected"),
                            mpatches.Patch(color="#CCCCCC",label="true boundary")],
                  loc="upper right",frameon=False)
    axes[-1].set_xlabel("Sample index",fontsize=9)
    plt.tight_layout()
    return _save("fig2_drift_detectors.png")


def fig3_f1_over_time(results):
    """Main result: F1 trajectory for each model, static vs adaptive."""
    nm=len(results)
    fig,axes=plt.subplots(nm,1,figsize=(13,3.8*nm),sharex=True,gridspec_kw={"hspace":0.16})
    if nm==1: axes=[axes]
    fig.suptitle("Figure 3 — F1 Over Time: Static vs Adaptive",fontsize=12,fontweight="bold")
    for ax,(mname,res) in zip(axes,results.items()):
        x=np.arange(res["n_win"]); _shade(ax,res["win_seas"],res["n_win"])
        ax.plot(x,res["sF1"],color=C["static"],lw=1.5,ls="--",label="Static",alpha=0.85)
        ax.plot(x,res["aF1"],color=C["adapt"],lw=1.8,label="Adaptive (DriftGuard)",alpha=0.9)
        first=True
        for rv in res["retrain_t"]:
            ax.axvline(rv,color=C["drift_c"],lw=1.0,ls=":",
                       label="retrain event" if first else "",alpha=0.8); first=False
        ax.set_ylim(-0.05,1.05); ax.set_ylabel("F1 Score")
        ax.set_title(f"{mname}   (mean ΔF1 = {np.mean(res['aF1'])-np.mean(res['sF1']):+.3f})",
                     fontsize=10,pad=3)
        ax.legend(loc="lower right",frameon=False,ncol=3)
    axes[-1].set_xlabel("Evaluation window",fontsize=9)
    plt.tight_layout()
    return _save("fig3_f1_over_time.png")


def fig4_summary_bars(results):
    """Aggregate F1 / Precision / Recall bar chart."""
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    fig.suptitle("Figure 4 — Aggregate Metrics: Static vs Adaptive",fontsize=12,fontweight="bold")
    mnames=list(results.keys()); x=np.arange(len(mnames)); w=0.32
    for ax,(metric,sk,ak) in zip(axes,[("F1","sF1","aF1"),("Precision","sP","aP"),("Recall","sR","aR")]):
        sv=[np.mean(results[m][sk]) for m in mnames]; av=[np.mean(results[m][ak]) for m in mnames]
        b1=ax.bar(x-w/2,sv,w,color=C["static"],alpha=0.83,label="Static")
        b2=ax.bar(x+w/2,av,w,color=C["adapt"],alpha=0.83,label="Adaptive")
        ax.set_xticks(x); ax.set_xticklabels([m.replace(" ","\n") for m in mnames],fontsize=7.5)
        ax.set_ylabel(metric); ax.set_title(metric); ax.set_ylim(0,1.12); ax.legend(frameon=False)
        for bar in list(b1)+list(b2):
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.01,
                    f"{bar.get_height():.2f}",ha="center",va="bottom",fontsize=7.5)
    plt.tight_layout()
    return _save("fig4_summary_bars.png")


def fig5_detector_table(drift_info, n_seasons):
    """Drift detector performance as a matplotlib table."""
    fig,ax=plt.subplots(figsize=(11,3.2))
    fig.suptitle("Figure 5 — Drift Detector Performance",fontsize=12,fontweight="bold")
    ax.axis("off")
    rows=[[dname,str(len(info["hits"])),f"{info['caught']}/{n_seasons-1}",
           f"{info['mean_lat']:.1f}",f"{info['ms']:.0f}",str(info["false_alarms"])]
           for dname,info in drift_info.items()]
    hdrs=["Detector","Detections","Caught","Mean latency (samples)","Runtime (ms)","False alarms"]
    tbl=ax.table(cellText=rows,colLabels=hdrs,loc="center",cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1.15,2.0)
    for (r,c),cell in tbl.get_celld().items():
        cell.set_edgecolor("white")
        if r==0: cell.set_facecolor(C["purple"]); cell.set_text_props(color="white",fontweight="bold")
        elif r%2==0: cell.set_facecolor("#F0EFFF")
        else: cell.set_facecolor("#FAFAFA")
    plt.tight_layout()
    return _save("fig5_detector_table.png")


def fig6_overhead(overhead):
    """Log-scale bar chart of retraining overhead."""
    fig,ax=plt.subplots(figsize=(8,4.5))
    fig.suptitle("Figure 6 — Retraining Overhead: Edge Deployability",fontsize=12,fontweight="bold")
    onames=list(overhead.keys()); means=[overhead[m]["mean"] for m in onames]
    stds=[overhead[m]["std"] for m in onames]; cols=[C["purple"],C["teal"],C["amber"]]
    bars=ax.bar(onames,means,yerr=stds,capsize=7,width=0.45,color=cols,alpha=0.85)
    ax.axhline(500,ls="--",lw=1,color="#AAAAAA",label="500 ms edge limit")
    ax.axhline(2000,ls=":",lw=1,color="#CCCCCC",label="2 s hard limit")
    ax.set_ylabel("Retraining time (ms)"); ax.set_yscale("log"); ax.legend(frameon=False)
    for bar,m,s in zip(bars,means,stds):
        ax.text(bar.get_x()+bar.get_width()/2,m+s*1.2+2,f"{m:.0f} ms",
                ha="center",va="bottom",fontsize=9,fontweight="bold")
    plt.tight_layout()
    return _save("fig6_overhead.png")


def fig7_f1_heatmap(results):
    """Adaptive F1 per season × evaluation window heatmap."""
    cmap=LinearSegmentedColormap.from_list("dg",["#FFF0EA","#1D9E75"])
    nm=len(results); fig,axes=plt.subplots(1,nm,figsize=(5.5*nm,4.8))
    if nm==1: axes=[axes]
    fig.suptitle("Figure 7 — Adaptive F1 per Season (Heatmap)",fontsize=12,fontweight="bold")
    for ax,(mname,res) in zip(axes,results.items()):
        ws=np.array(res["win_seas"]); af=np.array(res["aF1"])
        mat=[af[np.where(ws==s)[0]] if len(np.where(ws==s)[0]) else np.array([0.]) for s in range(N_SEASONS)]
        ml=max(len(r) for r in mat)
        mp=np.array([np.pad(r,(0,ml-len(r)),constant_values=np.nan) for r in mat])
        im=ax.imshow(mp,aspect="auto",cmap=cmap,vmin=0,vmax=1,interpolation="nearest")
        ax.set_yticks(range(N_SEASONS)); ax.set_yticklabels(SEASON_NAMES,fontsize=8)
        ax.set_xlabel("Window within season",fontsize=8); ax.set_title(mname,fontsize=9)
        plt.colorbar(im,ax=ax,label="F1",shrink=0.8)
    plt.tight_layout()
    return _save("fig7_f1_heatmap.png")


def fig8_delta_f1(results):
    """ΔF1 improvement bar per model."""
    fig,ax=plt.subplots(figsize=(9,4.2))
    fig.suptitle("Figure 8 — F1 Improvement: Adaptive vs Static",fontsize=12,fontweight="bold")
    deltas={m:np.mean(results[m]["aF1"])-np.mean(results[m]["sF1"]) for m in results}
    bcols=[C["adapt"] if v>=0 else C["coral"] for v in deltas.values()]
    bars=ax.bar(deltas.keys(),deltas.values(),color=bcols,alpha=0.85,width=0.4)
    ax.axhline(0,color="#999",lw=0.8); ax.set_ylabel("ΔF1  (Adaptive − Static)")
    for bar,v in zip(bars,deltas.values()):
        ax.text(bar.get_x()+bar.get_width()/2,v+(0.003 if v>=0 else -0.003),
                f"{v:+.4f}",ha="center",va="bottom" if v>=0 else "top",
                fontsize=10,fontweight="bold")
    plt.tight_layout()
    return _save("fig8_delta_f1.png")


def fig9_confusion_matrices(results):
    """2-column grid of confusion matrices: static vs adaptive."""
    nm=len(results)
    fig,axes=plt.subplots(nm,2,figsize=(8,3.5*nm),gridspec_kw={"hspace":0.45,"wspace":0.35})
    if nm==1: axes=[axes]
    fig.suptitle("Figure 9 — Confusion Matrices: Static vs Adaptive",fontsize=12,fontweight="bold")
    for row,(mname,res) in zip(axes,results.items()):
        yt=np.array(res["ytrue"])
        for ax,pred_list,title in zip(row,[res["spred"],res["apred"]],["Static","Adaptive"]):
            pred=np.array(pred_list); lp=len(pred)
            yt2=yt[:lp] if lp<=len(yt) else np.pad(yt,(0,lp-len(yt)))
            cm2=confusion_matrix(yt2,pred,labels=[0,1])
            sns.heatmap(cm2,annot=True,fmt="d",ax=ax,cmap="Blues",cbar=False,
                        xticklabels=["Normal","Anomaly"],yticklabels=["Normal","Anomaly"])
            ax.set_title(f"{mname}\n{title}",fontsize=9)
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.tight_layout()
    return _save("fig9_confusion_matrices.png")


def generate_all_figures(df, signal_all, true_bounds, drift_info,
                         results, overhead, samples_season, n_seasons):
    """Generate and save all 9 figures. Returns dict keyed fig1..fig9."""
    figs = {}
    figs["fig1"] = fig1_stream_overview(df, true_bounds, samples_season)
    figs["fig2"] = fig2_drift_detectors(signal_all, drift_info, true_bounds)
    figs["fig3"] = fig3_f1_over_time(results)
    figs["fig4"] = fig4_summary_bars(results)
    figs["fig5"] = fig5_detector_table(drift_info, n_seasons)
    figs["fig6"] = fig6_overhead(overhead)
    figs["fig7"] = fig7_f1_heatmap(results)
    figs["fig8"] = fig8_delta_f1(results)
    figs["fig9"] = fig9_confusion_matrices(results)
    return figs
