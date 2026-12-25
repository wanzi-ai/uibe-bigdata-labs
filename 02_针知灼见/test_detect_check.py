# -*- coding: utf-8 -*-
"""Overlay dark-blob detection on test frames where M1 and pc0 disagree most."""
import os
import json
import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
ROOT = os.path.join(BASE, "student_package")
FEAT = os.path.join(BASE, "features")

Xtr_full = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
Xte_full = np.load(os.path.join(FEAT, "v2_Xte.npy"))
with open(os.path.join(FEAT, "v2_geom_names.json")) as f:
    gnames = json.load(f)

labels = np.zeros(57)
with open(os.path.join(ROOT, "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)

preds = np.load(os.path.join(FEAT, "test_preds_variants.npy"))  # 4 variants x 200
# variant order: lin_zavg+pc0, ridge_zavg+pc0, avg-of-two-lin, ridge_zavg+pc0+lgb
p_m1 = None
# recompute M1 & pc0 preds quickly
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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
pc0_tr = navg(Xtr_full[:, -20]) .reshape(-1, 1)
pc0_te = navg(Xte_full[:, -20]).reshape(-1, 1)
lin = lambda: Pipeline([("sc", StandardScaler()), ("rg", LinearRegression())])
pM1 = lin().fit(zavg_tr, labels).predict(zavg_te)
pP0 = lin().fit(pc0_tr, labels).predict(pc0_te)
disagree = np.abs(pM1 - pP0)
order = np.argsort(disagree)[::-1]
worst = [int(i) + 300 for i in order[:8]]
print("worst disagreement frames:", worst, "diffs:", np.round(disagree[order[:8]], 2))

HANDLE_ROI = (1040, 380, 1280, 560)

def detect_dark(a):
    L = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    x0, y0, x1, y1 = HANDLE_ROI
    hmask = L[y0:y1, x0:x1] < 115
    lab, n = ndimage.label(hmask)
    info = None
    if n > 0:
        sizes = ndimage.sum(hmask, lab, range(1, n + 1))
        best = int(np.argmax(sizes)) + 1
        ys, xs = np.where(lab == best)
        info = dict(area=int(sizes[best - 1]), x=float(xs.mean() + x0), y=float(ys.mean() + y0),
                    ymin=int(ys.min() + y0), ymax=int(ys.max() + y0),
                    touches_top=bool(ys.min() == 0), touches_bot=bool(ys.max() == y1 - y0 - 1))
    return hmask, info

x0, y0, x1, y1 = 980, 330, 1420, 610
fig, axes = plt.subplots(2, 4, figsize=(24, 12))
for ax, fid in zip(axes.flat, worst):
    a = np.array(Image.open(os.path.join(ROOT, "test", "images", f"{fid}.jpg"))).astype(np.float32)
    hm, info = detect_dark(a)
    crop = a[y0:y1, x0:x1].astype(np.uint8)
    ax.imshow(crop)
    ys, xs = np.where(hm)
    ax.plot(xs + x0 - x0, ys + y0 - y0, "r.", ms=0.8)
    if info:
        ax.set_title(f"test {fid}  M1={pM1[fid-300]:.2f} pc0={pP0[fid-300]:.2f}\n"
                     f"area={info['area']} ymin={info['ymin']} ymax={info['ymax']} "
                     f"top={info['touches_top']} bot={info['touches_bot']}", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "test_detect_check.png"), dpi=90)
print("saved")
