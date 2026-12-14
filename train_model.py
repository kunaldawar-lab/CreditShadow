"""Trains the CreditShadow AI default model (logistic regression).

Data: UCI Polish companies bankruptcy data, file 5year.arff (financial ratios in year 5,
label = bankrupt within the following year). Put 5year.arff next to this script and run:
    python train_model.py
It prints test accuracy and writes ml_model.json, which the app loads. Needs scikit-learn.
"""
import json
import numpy as np
import pandas as pd

def load_arff(path):
    rows, cols, data = [], [], False
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("%"): continue
            if s.lower().startswith("@attribute"):
                cols.append(s.split()[1])
            elif s.lower().startswith("@data"):
                data = True
            elif data:
                rows.append(s.split(","))
    df = pd.DataFrame(rows, columns=cols).replace("?", np.nan)
    y = df.pop(cols[-1]).astype(int)
    X = df.astype(float)
    X.columns = [f"X{i+1}" for i in range(X.shape[1])]
    return X, y
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix

X, y = load_arff("5year.arff")
FEATS = ["X2","X3","X23","X26"]
NAMES = {"X1":"Return on assets (net profit / total assets)","X2":"Liabilities to assets","X3":"Working capital to assets",
         "X4":"Current ratio","X9":"Asset turnover (sales / total assets)","X23":"Net profit margin",
         "X26":"Cash profit to liabilities ((net profit + depreciation) / total liabilities)"}
Xtr, Xte, ytr, yte = train_test_split(X[FEATS], y, test_size=0.25, stratify=y, random_state=42)

def prep_fit(df):
    lo, hi, med = df.quantile(0.01), df.quantile(0.99), df.median()
    z = df.fillna(med).clip(lo, hi, axis=1)
    return dict(lo=lo, hi=hi, med=med, mean=z.mean(), std=z.std(ddof=0))
def prep(df, p):
    z = df.fillna(p["med"]).clip(p["lo"], p["hi"], axis=1)
    return (z - p["mean"]) / p["std"]

p = prep_fit(Xtr)
lr = LogisticRegression(C=1.0, max_iter=2000).fit(prep(Xtr, p), ytr)
prob = lr.predict_proba(prep(Xte, p))[:, 1]
auc = roc_auc_score(yte, prob)
print("Test companies:", len(yte), "bankrupt:", int(yte.sum()), "AUC:", round(auc, 3))
for t in [0.05, 0.10, 0.20]:
    tn, fp, fn, tp = confusion_matrix(yte, prob >= t).ravel()
    print(f"cutoff {t:.2f}: caught {tp}/{tp+fn} bankrupt ({tp/(tp+fn)*100:.0f}%), false alarms {fp}/{fp+tn} ({fp/(fp+tn)*100:.0f}%), accuracy {(tp+tn)/len(yte)*100:.0f}%")
# balanced-accuracy cutoff = base rate
print("Coefficients:")
for f, c in sorted(zip(FEATS, lr.coef_[0]), key=lambda x: -abs(x[1])):
    print(f"  {f} {NAMES[f][:40]:40s} {c:+.3f}")
# refit on all data for the app
pa = prep_fit(X[FEATS]); lra = LogisticRegression(C=1.0, max_iter=2000).fit(prep(X[FEATS], pa), y)
probs_all = lra.predict_proba(prep(X[FEATS], pa))[:, 1]
model = {
  "name": "Logistic regression default model",
  "trained_on": "UCI Polish companies bankruptcy data, 5th-year file (5,910 companies, 410 bankrupt within 1 year)",
  "features": FEATS, "labels": NAMES,
  "clip_low": [float(pa["lo"][f]) for f in FEATS], "clip_high": [float(pa["hi"][f]) for f in FEATS],
  "median": [float(pa["med"][f]) for f in FEATS], "mean": [float(pa["mean"][f]) for f in FEATS],
  "std": [float(pa["std"][f]) for f in FEATS],
  "coef": [float(c) for c in lra.coef_[0]], "intercept": float(lra.intercept_[0]),
  "test_auc": round(float(auc), 3), "test_companies": int(len(yte)), "test_bankrupt": int(yte.sum()),
  "base_rate": round(float(y.mean()), 4),
  "score_percentiles": [float(np.percentile(probs_all, q)) for q in range(0, 101)],
}
for t in [0.10]:
    tn, fp, fn, tp = confusion_matrix(yte, prob >= t).ravel()
    model.update(cutoff=t, caught_pct=round(tp/(tp+fn)*100), false_alarm_pct=round(fp/(fp+tn)*100),
                 accuracy_pct=round((tp+tn)/len(yte)*100))
json.dump(model, open("ml_model.json", "w"), indent=1)
print("saved; full-data coefs:", [round(c,3) for c in lra.coef_[0]])
