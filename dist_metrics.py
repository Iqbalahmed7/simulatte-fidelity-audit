#!/usr/bin/env python3
"""TIER A metrics — reads backtest_predictions_<dataset>.csv, computes the full honesty battery, prints an
auditable report. Nothing here re-runs any model; every number derives from the saved per-row file.
Usage: python dist_metrics.py <csv_path> <dataset_name>"""
import sys, csv, math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

def auc(p,y):
    pos=[p[i] for i in range(len(y)) if y[i]==1]; neg=[p[i] for i in range(len(y)) if y[i]==0]
    if not pos or not neg: return float("nan")
    return sum((1 if a>b else .5 if a==b else 0) for a in pos for b in neg)/(len(pos)*len(neg))
def brier(p,y): return float(np.mean((np.array(p)-np.array(y))**2))
def ece(p,y,bins=10):
    p=np.array(p); y=np.array(y); e=0.0
    for i in range(bins):
        lo,hi=i/bins,(i+1)/bins; m=(p>=lo)&(p<hi) if i<bins-1 else (p>=lo)&(p<=hi)
        if m.sum()==0: continue
        e+=abs(p[m].mean()-y[m].mean())*m.sum()/len(p)
    return float(e)
def reliability(p,y,bins=10):
    p=np.array(p); y=np.array(y); out=[]
    for i in range(bins):
        lo,hi=i/bins,(i+1)/bins; m=(p>=lo)&(p<hi) if i<bins-1 else (p>=lo)&(p<=hi)
        if m.sum(): out.append((round(lo,1),round(float(p[m].mean()),3),round(float(y[m].mean()),3),int(m.sum())))
    return out

path,name=sys.argv[1],sys.argv[2]
R=list(csv.DictReader(open(path)))
y=[int(r["actual"]) for r in R]
pred=[float(r["pred_leave_prob"]) for r in R]
naive=[float(r["naive_baseline_prob"]) for r in R]
clf=[float(r["classifier_prob"]) for r in R] if "classifier_prob" in R[0] else None
bl=[float(r["inferred_brand_loyalty"]) for r in R] if "inferred_brand_loyalty" in R[0] else None
ps=[float(r["inferred_price_sensitivity"]) for r in R] if "inferred_price_sensitivity" in R[0] else None
n=len(R); base=sum(y)/n
print(f"\n================ TIER A · {name} ================")
print(f"n={n}  actual churn base rate={base:.3f}  (naive_baseline_prob={naive[0]:.3f})")
print(f"\n1) RANKING   AUC(model)={auc(pred,y):.3f}" + (f"   AUC(classifier)={auc(clf,y):.3f}" if clf else ""))
print(f"\n2) CALIBRATION")
print(f"   Brier(model)={brier(pred,y):.4f}   ECE={ece(pred,y):.4f}")
# Platt + isotonic recalibration (fit on same set = in-sample optimistic; report as 'recalibratable to')
P=np.array(pred).reshape(-1,1); yy=np.array(y)
platt=LogisticRegression().fit(P,yy).predict_proba(P)[:,1]
iso=IsotonicRegression(out_of_bounds="clip").fit(np.array(pred),yy).predict(np.array(pred))
print(f"   Brier after Platt={brier(platt,y):.4f}   after isotonic={brier(iso,y):.4f}   (in-sample = best-case recalibration)")
print(f"   reliability (bin_lo, mean_pred, actual_rate, n):")
for b in reliability(pred,y): print(f"      {b}")
print(f"\n3) BEAT-THE-BASELINE (Brier; lower=better)")
bm,bn=brier(pred,y),brier(naive,y)
print(f"   Brier(model)={bm:.4f}  vs  Brier(naive pooled)={bn:.4f}   -> {'BEATS' if bm<bn else 'LOSES TO'} naive by {(bn-bm):+.4f} ({(bn-bm)/bn*100:+.0f}%)")
if clf:
    bc=brier(clf,y); print(f"   Brier(classifier)={bc:.4f}   -> model {'beats' if bm<bc else 'trails'} the trained classifier by {(bc-bm):+.4f}")
print(f"\n4) PREDICTION-DISTRIBUTION SPREAD (variance-compression check)")
pa=np.array(pred)
print(f"   std(pred)={pa.std():.3f}   mean={pa.mean():.3f}   %mass in [0.4,0.6]={100*((pa>=.4)&(pa<=.6)).mean():.0f}%")
print(f"   %at extremes (<0.1 or >0.9)={100*((pa<.1)|(pa>.9)).mean():.0f}%   (collapsed-to-0/1 would be high)")
if bl is not None:
    print(f"\n5) DRIVER SIGN + MAGNITUDE FIDELITY (gap = mean[driver|churn] - mean[driver|stay])")
    for nm,dv in [("brand_loyalty",bl),("price_sensitivity",ps)]:
        dv=np.array(dv); gap=dv[yy==1].mean()-dv[yy==0].mean()
        exp = "expect NEGATIVE (churners less loyal)" if nm=="brand_loyalty" else "expect POSITIVE (churners more price-driven)"
        ok = (gap<0) if nm=="brand_loyalty" else (gap>0)
        print(f"   {nm:18s} gap={gap:+.3f}  churn̄={dv[yy==1].mean():.2f} staȳ={dv[yy==0].mean():.2f}  [{exp}] sign {'CORRECT' if ok else 'WRONG'}")
print(f"\nCAVEAT: churn outcome is BINARY -> no continuous real distribution exists; KS/Wasserstein are NOT valid here (Tier B only).")
