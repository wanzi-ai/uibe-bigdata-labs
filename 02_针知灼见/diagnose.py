# -*- coding: utf-8 -*-
"""Diagnose temporal drift: feature-vs-depth scatter by frame index + temporal predictions."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import json

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr_geom = np.load(os.path.join(FEAT, "v2_Xtr_geom.npy"))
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

idx = np.arange(57)
key_feats = ["hd_y_min", "hd_x_max", "hd_y", "hd_entry_dist", "sh_len", "sh_angle",
             "wire_y_mean", "hd_tip_y", "hd_x", "hd_entry_dy"]

fig, axes = plt.subplots(2, 5, figsize=(26, 10))
for ax, kn in zip(axes.flat, key_feats):
    j = gnames.index(kn)
    x = Xtr_geom[:, j]
    sc = ax.scatter(x[:25], labels[:25], c="tab:red", label="frames 0-24", s=28)
    sc = ax.scatter(x[25:40], labels[25:40], c="tab:orange", label="25-39", s=28)
    sc = ax.scatter(x[40:], labels[40:], c="tab:blue", label="40-56", s=28)
    ax.set_title(f"{kn}", fontsize=12)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "drift_scatter.png"), dpi=90)
print("scatter saved")

# temporal predictions detail
Xtr = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
Xte = np.load(os.path.join(FEAT, "v2_Xte.npy"))
tr, va = np.arange(40), np.arange(40, 57)
mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=10.0))])
m = mk().fit(Xtr[tr], labels[tr])
pv = m.predict(Xtr[va])
mk2 = lambda: Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=10.0))])
m2 = mk2().fit(Xtr, labels)
pv_all = m2.predict(Xtr)
pv_te = m2.predict(Xte)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(idx, labels, "k.-", label="truth")
ax.plot(idx[:40], pv_all[:40], "g.-", label="fit (in-train)")
ax.plot(idx[40:], pv, "b.-", label="pred (trained on 0-39)")
ax.plot(np.arange(300, 500), pv_te, "m.-", alpha=0.6, label="pred test 300-499")
ax.set_xlabel("frame")
ax.set_ylabel("depth mm")
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "temporal_pred.png"), dpi=90)
print("pred curve saved")

# numeric: linear fit single feature temporal MAE
rep = []
from scipy.stats import linregress
for kn in key_feats:
    j = gnames.index(kn)
    x = Xtr_geom[:, j]
    ok = np.isfinite(x)
    sl, ic, r, p, se = linregress(x[ok][:40], labels[ok][:40])
    pred40 = sl * x[40:] + ic
    rep.append(f"{kn:16s} r(0-39)={r:+.3f}  temporalMAE={np.abs(pred40 - labels[40:]).mean():.3f}")

with open(os.path.join(FEAT, "drift_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("done")
