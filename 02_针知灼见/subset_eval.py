# -*- coding: utf-8 -*-
"""
Subset selection with multiple temporal folds.
Folds:
  A: train 0-39   -> val 40-56   (reinsertion phase)
  B: train 25-56  -> val 0-24    (extrapolation to deep cluster)
  C: train 0-29   -> val 30-44
  D: train 0-14+25-56 -> val 15-24
  E: random blocked (reference)
Models: linear (ridge small alpha), LGB on subsets.
"""
import os
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr_geom = np.load(os.path.join(FEAT, "v2_Xtr_geom.npy"))
Xtr_avg = Xtr = np.load(os.path.join(FEAT, "v2_Xtr.npy"))[:, 30:60]  # neighbor-avg geom
with open(os.path.join(FEAT, "v2_geom_names.json")) as f:
    gnames = json.load(f) if False else None
import json
with open(os.path.join(FEAT, "v2_geom_names.json")) as f:
    gnames = json.load(f)

labels = np.zeros(57)
with open(os.path.join(BASE, "student_package", "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)

def cols(names, avg=False):
    src = Xtr_avg if avg else Xtr_geom
    return src[:, [gnames.index(n) for n in names]]

def ridge_mk():
    return Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1.0))])

def lgb_mk():
    return lgb.LGBMRegressor(n_estimators=100, learning_rate=0.08, num_leaves=7,
                             min_child_samples=5, subsample=0.9, subsample_freq=1,
                             colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0,
                             random_state=0, verbose=-1)

FOLDS = {
    "A": (np.arange(40), np.arange(40, 57)),
    "B": (np.arange(25, 57), np.arange(0, 25)),
    "C": (np.arange(30), np.arange(30, 45)),
    "D": (np.concatenate([np.arange(15), np.arange(25, 57)]), np.arange(15, 25)),
}

subsets = {
    "hd_y_min": ["hd_y_min"],
    "y_min+wire": ["hd_y_min", "wire_y_mean"],
    "y_min+wire+xmax": ["hd_y_min", "wire_y_mean", "hd_x_max"],
    "y_min+angle": ["hd_y_min", "sh_angle"],
    "y_min+wire+angle": ["hd_y_min", "wire_y_mean", "sh_angle"],
    "y_min+wire+angle+dist": ["hd_y_min", "wire_y_mean", "sh_angle", "hd_entry_dist"],
    "big6": ["hd_y_min", "wire_y_mean", "hd_x_max", "hd_entry_dist", "sh_len", "sh_angle"],
    "big6_avg": ["hd_y_min", "wire_y_mean", "hd_x_max", "hd_entry_dist", "sh_len", "sh_angle"],
}

lines = []
lines.append("=== linear (ridge a=1) on raw geom features ===")
for sname, feats in subsets.items():
    avg = sname.endswith("_avg")
    X = cols(feats, avg=avg)
    row = [f"{sname:22s}"]
    for fname, (tr, va) in FOLDS.items():
        m = ridge_mk().fit(X[tr], labels[tr])
        mae = np.abs(m.predict(X[va]) - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
    lines.append("  ".join(row))

lines.append("")
lines.append("=== lgb on subsets ===")
for sname, feats in subsets.items():
    avg = sname.endswith("_avg")
    X = cols(feats, avg=avg)
    row = [f"{sname:22s}"]
    for fname, (tr, va) in FOLDS.items():
        m = lgb_mk().fit(X[tr], labels[tr])
        mae = np.abs(m.predict(X[va]) - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
    lines.append("  ".join(row))

lines.append("")
lines.append("=== ensemble: 0.5*ridge+0.5*lgb per subset ===")
for sname, feats in subsets.items():
    avg = sname.endswith("_avg")
    X = cols(feats, avg=avg)
    row = [f"{sname:22s}"]
    for fname, (tr, va) in FOLDS.items():
        p1 = ridge_mk().fit(X[tr], labels[tr]).predict(X[va])
        p2 = lgb_mk().fit(X[tr], labels[tr]).predict(X[va])
        mae = np.abs(0.5 * p1 + 0.5 * p2 - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
    lines.append("  ".join(row))

# single-feature temporal table for reference
from scipy.stats import linregress
lines.append("")
lines.append("=== single-feature temporal MAE (fold A) ===")
singles = []
for j, gn in enumerate(gnames):
    x = Xtr_geom[:, j]
    ok = np.isfinite(x) & (np.std(x) > 1e-9)
    if ok.sum() < 40:
        continue
    sl, ic, r, p, se = linregress(x[ok][:40], labels[ok][:40])
    if not np.isfinite(sl):
        continue
    mae = np.abs(sl * x[40:] + ic - labels[40:]).mean()
    singles.append((mae, gn, r))
singles.sort()
for mae, gn, r in singles[:12]:
    lines.append(f"  {gn:18s} foldA_MAE={mae:.3f}  r={r:+.3f}")

with open(os.path.join(FEAT, "subset_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("done")
