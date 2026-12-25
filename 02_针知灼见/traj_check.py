# -*- coding: utf-8 -*-
"""Plot test prediction trajectories from both models + feature consistency checks."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr_full = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
Xte_full = np.load(os.path.join(FEAT, "v2_Xte.npy"))
with open(os.path.join(FEAT, "v2_geom_names.json")) as f:
    gnames = json.load(f)
Ptr_pca = Xtr_full[:, -20:]
Pte_pca = Xte_full[:, -20:]

labels = np.zeros(57)
with open(os.path.join(BASE, "student_package", "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)


def navg(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    out = np.zeros_like(x)
    for t in range(n):
        rows, w = [], []
        if t > 0:
            rows.append(x[t - 1]); w.append(0.25)
        rows.append(x[t]); w.append(0.5)
        if t < n - 1:
            rows.append(x[t + 1]); w.append(0.25)
        W = np.array(w)
        out[t] = (np.stack(rows) * W.reshape(-1, *([1] * (x.ndim - 1)))).sum(axis=0) / W.sum()
    return out


a_tr = Xtr_full[:, gnames.index("hd_y_min") + 30]
b_tr = Xtr_full[:, gnames.index("wire_y_mean") + 30]
a_te = Xte_full[:, gnames.index("hd_y_min") + 30]
b_te = Xte_full[:, gnames.index("wire_y_mean") + 30]
ma, sa = a_tr.mean(), a_tr.std()
mb, sb = b_tr.mean(), b_tr.std()

zavg_tr = (((a_tr - ma) / sa + (b_tr - mb) / sb) / 2).reshape(-1, 1)
zavg_te = (((a_te - ma) / sa + (b_te - mb) / sb) / 2).reshape(-1, 1)
pc0_tr = navg(Ptr_pca[:, 0]).reshape(-1, 1)
pc0_te = navg(Pte_pca[:, 0]).reshape(-1, 1)

lin = lambda: Pipeline([("sc", StandardScaler()), ("rg", LinearRegression())])
p_m1 = lin().fit(zavg_tr, labels).predict(zavg_te)
p_pc0 = lin().fit(pc0_tr, labels).predict(pc0_te)

test_ids = np.arange(300, 500)
fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
axes[0].plot(test_ids, p_m1, "b-", lw=0.8)
axes[0].set_title("M1 (handle height) test predictions")
axes[0].grid(alpha=0.3)
axes[1].plot(test_ids, p_pc0, "r-", lw=0.8)
axes[1].set_title("M4 (patch pc0) test predictions")
axes[1].grid(alpha=0.3)
axes[2].plot(test_ids, 0.5 * (p_m1 + p_pc0), "g-", lw=0.8)
axes[2].set_title("ensemble test predictions")
axes[2].set_xlabel("test frame id")
axes[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(BASE, "test_traj.png"), dpi=90)

# feature consistency: corr(a,b) on train vs test
rep = []
ca = np.corrcoef(a_tr, b_tr)[0, 1]
cb = np.corrcoef(a_te, b_te)[0, 1]
rep.append(f"corr(hd_y_min_navg, wire_y_mean_navg)  train={ca:.3f}  test={cb:.3f}")
rep.append(f"hd_y_min_navg: train mean={a_tr.mean():.1f} std={a_tr.std():.1f} | test mean={a_te.mean():.1f} std={a_te.std():.1f}")
rep.append(f"wire_y_mean_navg: train mean={b_tr.mean():.1f} std={b_tr.std():.1f} | test mean={b_te.mean():.1f} std={b_te.std():.1f}")
rep.append(f"pc0_navg: train mean={pc0_tr.mean():.3f} std={pc0_tr.std():.3f} min={pc0_tr.min():.3f} max={pc0_tr.max():.3f}")
rep.append(f"          test mean={pc0_te.mean():.3f} std={pc0_te.std():.3f} min={pc0_te.min():.3f} max={pc0_te.max():.3f}")
rep.append(f"zavg: train mean={zavg_tr.mean():.3f} std={zavg_tr.std():.3f} min={zavg_tr.min():.3f} max={zavg_tr.max():.3f}")
rep.append(f"      test mean={zavg_te.mean():.3f} std={zavg_te.std():.3f} min={zavg_te.min():.3f} max={zavg_te.max():.3f}")
# per-frame diffs of consecutive predictions (smoothness)
d1 = np.abs(np.diff(p_m1)).mean()
d2 = np.abs(np.diff(p_pc0)).mean()
rep.append(f"mean |delta pred| between consecutive test frames: M1={d1:.3f} pc0={d2:.3f}")
# train label consecutive diffs for reference
dtr = np.abs(np.diff(labels)).mean()
rep.append(f"train |delta label| consecutive: {dtr:.3f}")

with open(os.path.join(FEAT, "consistency_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("done")
