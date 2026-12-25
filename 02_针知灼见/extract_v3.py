# -*- coding: utf-8 -*-
"""
Fixed handle detection: pick dark component nearest to the insertion region,
not the largest. Recompute geometry features for train+test, rebuild M1,
check M1-vs-pc0 agreement on test.
"""
import os
import json
import numpy as np
from PIL import Image
from scipy import ndimage

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
ROOT = os.path.join(BASE, "student_package")
FEAT = os.path.join(BASE, "features")

HANDLE_ROI = (1040, 380, 1280, 560)
ENTRY_APPROX = np.array([1075.0, 525.0])
SHAFT_ROI = (1010, 435, 1270, 585)
WIRE_ROI = (1000, 340, 1500, 700)


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def extract_v3(a):
    L = lum(a)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    f = {}

    # ---- handle: dark components, pick nearest to insertion ----
    x0, y0, x1, y1 = HANDLE_ROI
    roiL = L[y0:y1, x0:x1]
    hmask = roiL < 115
    lab, n = ndimage.label(hmask)
    chosen = None
    if n > 0:
        best_score = None
        for ci in range(1, n + 1):
            ys, xs = np.where(lab == ci)
            area = len(xs)
            if area < 60 or area > 9000:
                continue
            cy, cx = ys.mean() + y0, xs.mean() + x0
            d = np.hypot(cx - ENTRY_APPROX[0], cy - ENTRY_APPROX[1])
            if best_score is None or d < best_score:
                best_score = d
                chosen = (ys, xs, area, cx, cy)
    if chosen is not None:
        ys, xs, area, cx, cy = chosen
        f["hd_area"] = float(area)
        f["hd_x"] = float(cx)
        f["hd_y"] = float(cy)
        f["hd_x_min"] = float(xs.min() + x0)
        f["hd_x_max"] = float(xs.max() + x0)
        f["hd_y_min"] = float(ys.min() + y0)
        f["hd_y_max"] = float(ys.max() + y0)
        i_left = np.argmin(xs)
        f["hd_tip_x"] = float(xs[i_left] + x0)
        f["hd_tip_y"] = float(ys[i_left] + y0)
        i_bot = np.argmax(ys)
        f["hd_bot_x"] = float(xs[i_bot] + x0)
        f["hd_bot_y"] = float(ys[i_bot] + y0)
    else:
        for k in ["hd_area", "hd_x", "hd_y", "hd_x_min", "hd_x_max", "hd_y_min",
                  "hd_y_max", "hd_tip_x", "hd_tip_y", "hd_bot_x", "hd_bot_y"]:
            f[k] = np.nan
    hx, hy = f["hd_x"], f["hd_y"]
    if np.isfinite(hx):
        f["hd_entry_dist"] = float(np.hypot(hx - ENTRY_APPROX[0], hy - ENTRY_APPROX[1]))
        f["hd_entry_dx"] = float(hx - ENTRY_APPROX[0])
        f["hd_entry_dy"] = float(hy - ENTRY_APPROX[1])
        f["hdtip_entry_dist"] = float(np.hypot(f["hd_tip_x"] - ENTRY_APPROX[0],
                                               f["hd_tip_y"] - ENTRY_APPROX[1]))
    else:
        f["hd_entry_dist"] = np.nan
        f["hd_entry_dx"] = np.nan
        f["hd_entry_dy"] = np.nan
        f["hdtip_entry_dist"] = np.nan

    # ---- shaft ----
    sx0, sy0, sx1, sy1 = SHAFT_ROI
    sL = L[sy0:sy1, sx0:sx1]
    sRGB = a[sy0:sy1, sx0:sx1]
    mx = sRGB.max(axis=2)
    mn = sRGB.min(axis=2)
    bright = (sL > 183) & ((mx - mn) < 48)
    if np.isfinite(hx):
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
        bright &= xx < (hx + 8)
    ys, xs = np.where(bright)
    f["sh_count"] = float(len(xs))
    if len(xs) > 5:
        pts = np.stack([xs + sx0, ys + sy0], axis=1).astype(np.float64)
        c = pts.mean(axis=0)
        p = pts - c
        u, s, vt = np.linalg.svd(p, full_matrices=False)
        proj = p @ vt[0]
        f["sh_len"] = float(proj.max() - proj.min())
        f["sh_x_mean"] = float(c[0])
        f["sh_y_mean"] = float(c[1])
        f["sh_x_min"] = float(pts[:, 0].min())
        f["sh_x_max"] = float(pts[:, 0].max())
        f["sh_y_min"] = float(pts[:, 1].min())
        f["sh_y_max"] = float(pts[:, 1].max())
        f["sh_angle"] = float(np.arctan2(vt[0, 1], vt[0, 0]))
    else:
        for k in ["sh_len", "sh_x_mean", "sh_y_mean", "sh_x_min", "sh_x_max",
                  "sh_y_min", "sh_y_max", "sh_angle"]:
            f[k] = 0.0

    # ---- wire ----
    wx0, wy0, wx1, wy1 = WIRE_ROI
    wRGB = a[wy0:wy1, wx0:wx1]
    wr, wg, wb = wRGB[..., 0], wRGB[..., 1], wRGB[..., 2]
    wL = lum(wRGB)
    wire = (wr > 130) & (wr - wb > 60) & (wL > 90) & (wr - wg > 10) & (wg - wb > 10)
    ys, xs = np.where(wire)
    f["wire_count"] = float(len(xs))
    if len(xs) > 3:
        f["wire_x_mean"] = float(xs.mean() + wx0)
        f["wire_y_mean"] = float(ys.mean() + wy0)
        f["wire_y_min"] = float(ys.min() + wy0)
    else:
        f["wire_x_mean"] = 0.0
        f["wire_y_mean"] = 0.0
        f["wire_y_min"] = 0.0
    return f


def load(id_, split):
    d = os.path.join(ROOT, split, "images")
    return np.array(Image.open(os.path.join(d, f"{id_}.jpg"))).astype(np.float32)


train_feats = [extract_v3(load(i, "train")) for i in range(57)]
test_feats = [extract_v3(load(i, "test")) for i in range(300, 500)]

gnames = sorted(train_feats[0].keys())
Xtr_geom = np.array([[f[k] for k in gnames] for f in train_feats])
Xte_geom = np.array([[f[k] for k in gnames] for f in test_feats])


def navg_cols(X):
    X = np.nan_to_num(X, nan=0.0)
    out = np.zeros_like(X)
    n = len(X)
    for t in range(n):
        rows, w = [], []
        if t > 0:
            rows.append(X[t - 1]); w.append(0.25)
        rows.append(X[t]); w.append(0.5)
        if t < n - 1:
            rows.append(X[t + 1]); w.append(0.25)
        W = np.array(w)
        out[t] = (np.stack(rows) * W.reshape(-1, 1)).sum(axis=0) / W.sum()
    return out


Xtr_avg = navg_cols(Xtr_geom)
Xte_avg = navg_cols(Xte_geom)

np.save(os.path.join(FEAT, "v3_Xtr_geom.npy"), Xtr_geom)
np.save(os.path.join(FEAT, "v3_Xte_geom.npy"), Xte_geom)
np.save(os.path.join(FEAT, "v3_Xtr_avg.npy"), Xtr_avg)
np.save(os.path.join(FEAT, "v3_Xte_avg.npy"), Xte_avg)
with open(os.path.join(FEAT, "v3_geom_names.json"), "w") as f:
    json.dump(gnames, f)

# quick check: corr of hd_y_min with wire_y_mean now
labels = np.zeros(57)
with open(os.path.join(ROOT, "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)

j_ymin = gnames.index("hd_y_min")
j_wire = gnames.index("wire_y_mean")
rep = []
rep.append(f"train corr(hd_y_min, wire_y_mean) = {np.corrcoef(Xtr_avg[:, j_ymin], Xtr_avg[:, j_wire])[0,1]:.3f}")
rep.append(f"test  corr(hd_y_min, wire_y_mean) = {np.corrcoef(Xte_avg[:, j_ymin], Xte_avg[:, j_wire])[0,1]:.3f}")
rep.append(f"train hd_y_min mean={Xtr_avg[:, j_ymin].mean():.1f} std={Xtr_avg[:, j_ymin].std():.1f}")
rep.append(f"test  hd_y_min mean={Xte_avg[:, j_ymin].mean():.1f} std={Xte_avg[:, j_ymin].std():.1f}")
rep.append(f"train wire_y_mean mean={Xtr_avg[:, j_wire].mean():.1f} std={Xtr_avg[:, j_wire].std():.1f}")
rep.append(f"test  wire_y_mean mean={Xte_avg[:, j_wire].mean():.1f} std={Xte_avg[:, j_wire].std():.1f}")
rep.append(f"NaN train rows: {int((~np.isfinite(Xtr_geom).all(axis=1)).sum())}")
rep.append(f"NaN test rows: {int((~np.isfinite(Xte_geom).all(axis=1)).sum())}")

from scipy.stats import pearsonr
rep.append("")
rep.append("v3 geometry corr with depth (train):")
for j, gn in enumerate(gnames):
    x = Xtr_geom[:, j]
    ok = np.isfinite(x) & (np.std(x) > 1e-9)
    if ok.sum() < 10:
        rep.append(f"  {gn:18s} (degenerate)")
        continue
    rep.append(f"  {gn:18s} pearson={pearsonr(x[ok], labels[ok])[0]:+.3f}")

with open(os.path.join(FEAT, "v3_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("done")
