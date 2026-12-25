# -*- coding: utf-8 -*-
"""Final submission: 0.5*p4_ridge + 0.5*pc0, clip [0,8.5], write submission.txt."""
import os
import json
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
ROOT = os.path.join(BASE, "student_package")
FEAT = os.path.join(BASE, "features")

Xtr_geom = np.load(os.path.join(FEAT, "v3_Xtr_geom.npy"))
Xte_geom = np.load(os.path.join(FEAT, "v3_Xte_geom.npy"))
Xtr_avg = np.load(os.path.join(FEAT, "v3_Xtr_avg.npy"))
Xte_avg = np.load(os.path.join(FEAT, "v3_Xte_avg.npy"))
with open(os.path.join(FEAT, "v3_geom_names.json")) as f:
    gnames = json.load(f)

Xtr_full = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
Xte_full = np.load(os.path.join(FEAT, "v2_Xte.npy"))
Ptr_pca = Xtr_full[:, -20:]
Pte_pca = Xte_full[:, -20:]

labels = np.zeros(57)
with open(os.path.join(ROOT, "train", "train.txt"), encoding="utf-8") as f:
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


pc0_tr = navg(Ptr_pca[:, 0]).reshape(-1, 1)
pc0_te = navg(Pte_pca[:, 0]).reshape(-1, 1)

def gcol_tr(name):
    return Xtr_avg[:, gnames.index(name)]

def gcol_te(name):
    return Xte_avg[:, gnames.index(name)]

p4_tr = np.stack([gcol_tr("hd_y_min"), gcol_tr("wire_y_mean"),
                  gcol_tr("sh_angle"), gcol_tr("hdtip_entry_dist")], axis=1)
p4_te = np.stack([gcol_te("hd_y_min"), gcol_te("wire_y_mean"),
                  gcol_te("sh_angle"), gcol_te("hdtip_entry_dist")], axis=1)

ridge_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1.0))])
lin_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", LinearRegression())])

p_geo = ridge_mk().fit(p4_tr, labels).predict(p4_te)
p_pc0 = lin_mk().fit(pc0_tr, labels).predict(pc0_te)
pred = 0.5 * p_geo + 0.5 * p_pc0
pred = np.clip(pred, 0.0, 8.5)

# ---- write submission ----
sub_path = os.path.join(BASE, "submission.txt")
with open(sub_path, "w", encoding="utf-8") as f:
    for i, fid in enumerate(range(300, 500)):
        f.write(f"{fid}.jpg {pred[i]:.6f}\n")
print(f"submission written: {sub_path}")

# verify format against sample
with open(os.path.join(ROOT, "sample_submission.txt"), encoding="utf-8") as f:
    sample = [l.strip() for l in f if l.strip()]
with open(sub_path, encoding="utf-8") as f:
    mine = [l.strip() for l in f if l.strip()]
ok_names = all(s.split()[0] == m.split()[0] for s, m in zip(sample, mine))
rep = [f"lines: sample={len(sample)} mine={len(mine)}",
       f"names match: {ok_names}",
       f"pred stats: min={pred.min():.3f} max={pred.max():.3f} mean={pred.mean():.3f} std={pred.std():.3f}",
       f"train stats: min={labels.min():.3f} max={labels.max():.3f} mean={labels.mean():.3f} std={labels.std():.3f}"]
rep.append(f"first 3: {mine[:3]}")
rep.append(f"last 3: {mine[-3:]}")

# ---- final trajectory plot + sanity frames ----
test_ids = np.arange(300, 500)
fig, ax = plt.subplots(figsize=(14, 4.5))
ax.plot(test_ids, pred, "g-", lw=1)
ax.set_xlabel("test frame")
ax.set_ylabel("predicted depth (mm)")
ax.grid(alpha=0.3)
ax.set_title("final test predictions (0.5*geo + 0.5*pc0)")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "final_pred_traj.png"), dpi=90)

# pick peak / trough / middle frames for visual check
i_peak = int(np.argmax(pred))
i_trough = int(np.argmin(pred))
i_mid = int(np.argsort(pred)[len(pred) // 2])
rep.append(f"peak frame {300+i_peak} pred={pred[i_peak]:.3f}")
rep.append(f"trough frame {300+i_trough} pred={pred[i_trough]:.3f}")
rep.append(f"mid frame {300+i_mid} pred={pred[i_mid]:.3f}")

# find nearest train frames by predicted value for visual comparison
def nearest_train(v):
    return int(np.argmin(np.abs(labels - v)))

rep.append(f"nearest train to peak: {nearest_train(pred[i_peak])} (depth {labels[nearest_train(pred[i_peak])]:.2f})")
rep.append(f"nearest train to trough: {nearest_train(pred[i_trough])} (depth {labels[nearest_train(pred[i_trough])]:.2f})")

with open(os.path.join(FEAT, "submission_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("done")
