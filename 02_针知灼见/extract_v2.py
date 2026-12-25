# -*- coding: utf-8 -*-
"""
Feature extraction v2 — cleaner masks + neighbor-averaged features.
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage
import json

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
ROOT = os.path.join(BASE, "student_package")
OUT_DIR = os.path.join(BASE, "features")
os.makedirs(OUT_DIR, exist_ok=True)

# ROIs (full-res 1920x1080)
HANDLE_ROI = (1040, 380, 1280, 560)   # black winding lives here
SHAFT_ROI = (1010, 435, 1270, 585)    # visible shaft over skin (below wall)
WIRE_ROI = (1000, 340, 1500, 700)
PATCH_BOX = (1000, 330, 1400, 580)
PATCH_SIZE = (80, 50)
ENTRY_REF = np.array([1065.0, 522.0])


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def extract_core(a):
    L = lum(a)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    f = {}

    # ---- handle: dark winding only ----
    x0, y0, x1, y1 = HANDLE_ROI
    roiL = L[y0:y1, x0:x1]
    hmask = roiL < 115
    lab, n = ndimage.label(hmask)
    if n > 0:
        sizes = ndimage.sum(hmask, lab, range(1, n + 1))
        best = int(np.argmax(sizes)) + 1
        ys, xs = np.where(lab == best)
        f["hd_area"] = float(sizes[best - 1])
        f["hd_x"] = float(xs.mean() + x0)
        f["hd_y"] = float(ys.mean() + y0)
        f["hd_x_min"] = float(xs.min() + x0)
        f["hd_x_max"] = float(xs.max() + x0)
        f["hd_y_min"] = float(ys.min() + y0)
        f["hd_y_max"] = float(ys.max() + y0)
        # leftmost point of winding = where shaft emerges
        i_left = np.argmin(xs)
        f["hd_tip_x"] = float(xs[i_left] + x0)
        f["hd_tip_y"] = float(ys[i_left] + y0)
        # bottom point
        i_bot = np.argmax(ys)
        f["hd_bot_x"] = float(xs[i_bot] + x0)
        f["hd_bot_y"] = float(ys[i_bot] + y0)
    else:
        for k in ["hd_area", "hd_x", "hd_y", "hd_x_min", "hd_x_max", "hd_y_min",
                  "hd_y_max", "hd_tip_x", "hd_tip_y", "hd_bot_x", "hd_bot_y"]:
            f[k] = np.nan
    hx, hy = f.get("hd_x", np.nan), f.get("hd_y", np.nan)

    if np.isfinite(hx):
        f["hd_entry_dist"] = float(np.hypot(hx - ENTRY_REF[0], hy - ENTRY_REF[1]))
        f["hd_entry_dy"] = float(hy - ENTRY_REF[1])
        f["hd_entry_dx"] = float(hx - ENTRY_REF[0])
        f["hdtip_entry_dist"] = float(np.hypot(f["hd_tip_x"] - ENTRY_REF[0],
                                               f["hd_tip_y"] - ENTRY_REF[1]))

    # ---- shaft: bright low-sat thin line over skin ----
    sx0, sy0, sx1, sy1 = SHAFT_ROI
    sL = L[sy0:sy1, sx0:sx1]
    sRGB = a[sy0:sy1, sx0:sx1]
    mx = sRGB.max(axis=2)
    mn = sRGB.min(axis=2)
    bright = (sL > 183) & ((mx - mn) < 48)
    if np.isfinite(hx):
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
        bright &= xx < (hx + 8)   # left of handle to skip finger highlights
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
        # principal axis angle
        f["sh_angle"] = float(np.arctan2(vt[0, 1], vt[0, 0]))
        # lower-left endpoint approx (tip towards skin)
        i_end = np.argmin(proj)
        f["sh_end_x"] = float(pts[i_end, 0])
        f["sh_end_y"] = float(pts[i_end, 1])
    else:
        for k in ["sh_len", "sh_x_mean", "sh_y_mean", "sh_x_min", "sh_x_max",
                  "sh_y_min", "sh_y_max", "sh_angle", "sh_end_x", "sh_end_y"]:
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


# ---------- collect ----------
train_ids = list(range(57))
test_ids = list(range(300, 500))

train_feats, test_feats = [], []
train_patches, test_patches = [], []

for i in train_ids:
    a = load(i, "train")
    train_feats.append(extract_core(a))
    train_patches.append(np.array(Image.fromarray(a.astype(np.uint8)).crop(PATCH_BOX)
                                  .convert("L").resize(PATCH_SIZE, Image.BILINEAR),
                                  dtype=np.float32).flatten())
for i in test_ids:
    a = load(i, "test")
    test_feats.append(extract_core(a))
    test_patches.append(np.array(Image.fromarray(a.astype(np.uint8)).crop(PATCH_BOX)
                                 .convert("L").resize(PATCH_SIZE, Image.BILINEAR),
                                 dtype=np.float32).flatten())

geom_names = sorted(train_feats[0].keys())
Xtr_geom = np.array([[f[k] for k in geom_names] for f in train_feats])
Xte_geom = np.array([[f[k] for k in geom_names] for f in test_feats])
Ptr = np.stack(train_patches)
Pte = np.stack(test_patches)

# ---------- neighbor-averaged geometry features (denoise) ----------
def neigh_avg(X):
    """avg of t-1,t,t+1 with weights .25/.5/.25; edges use available frames."""
    n = len(X)
    out = np.zeros_like(X)
    for t in range(n):
        rows = []
        w = []
        if t > 0:
            rows.append(X[t - 1]); w.append(0.25)
        rows.append(X[t]); w.append(0.5)
        if t < n - 1:
            rows.append(X[t + 1]); w.append(0.25)
        W = np.array(w)[:, None]
        out[t] = (np.stack(rows) * W).sum(axis=0) / W.sum()
    return out

Xtr_geom_avg = neigh_avg(np.nan_to_num(Xtr_geom, nan=0.0))
Xte_geom_avg = neigh_avg(np.nan_to_num(Xte_geom, nan=0.0))

# static background diff features
med = np.median(np.concatenate([Ptr, Pte], axis=0), axis=0).reshape(PATCH_SIZE[1], PATCH_SIZE[0])  # 50x80
def diff_feats(P):
    P2 = P.reshape(len(P), PATCH_SIZE[1], PATCH_SIZE[0])
    d = np.abs(P2 - med[None, :, :])
    # needle ROI in patch coords: full-res x 1020-1280,y 420-580 ->
    # px = (x-1000)/400*80, py = (y-330)/250*50
    px0, px1 = int((1020 - 1000) / 400 * 80), int((1280 - 1000) / 400 * 80)
    py0, py1 = int((420 - 330) / 250 * 50), int((580 - 330) / 250 * 50)
    sub = d[:, py0:py1, px0:px1]
    feats = np.zeros((len(P), 5))
    for i in range(len(P)):
        s = sub[i]
        feats[i, 0] = s.mean()
        feats[i, 1] = (s > 25).sum()
        ys, xs = np.where(s > 25)
        if len(xs) > 0:
            feats[i, 2] = xs.mean()
            feats[i, 3] = ys.mean()
            feats[i, 4] = xs.min()
    return feats

Dtr = diff_feats(Ptr)
Dte = diff_feats(Pte)

# PCA of patch
from sklearn.decomposition import PCA
pca = PCA(n_components=20, random_state=0)
Ptr_pca = pca.fit_transform(Ptr)
Pte_pca = pca.transform(Pte)

# final matrices
Xtr = np.hstack([np.nan_to_num(Xtr_geom, nan=0.0), Xtr_geom_avg, Dtr, Ptr_pca])
Xte = np.hstack([np.nan_to_num(Xte_geom, nan=0.0), Xte_geom_avg, Dte, Pte_pca])

np.save(os.path.join(OUT_DIR, "v2_Xtr.npy"), Xtr)
np.save(os.path.join(OUT_DIR, "v2_Xte.npy"), Xte)
np.save(os.path.join(OUT_DIR, "v2_Xtr_geom.npy"), Xtr_geom)
np.save(os.path.join(OUT_DIR, "v2_Xte_geom.npy"), Xte_geom)
with open(os.path.join(OUT_DIR, "v2_geom_names.json"), "w") as f:
    json.dump(geom_names, f)

# correlation report
from scipy.stats import spearmanr, pearsonr
labels = np.zeros(57)
with open(os.path.join(ROOT, "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)

rep = [f"geom {Xtr_geom.shape}, avg {Xtr_geom_avg.shape}, diff {Dtr.shape}, pca {Ptr_pca.shape}", ""]
rep.append("geometry feature corr with depth:")
for j, nm_ in enumerate(geom_names):
    x = Xtr_geom[:, j]
    ok = np.isfinite(x) & (np.std(x) > 0)
    if ok.sum() < 10:
        rep.append(f"  {nm_:18s} (degenerate)")
        continue
    rep.append(f"  {nm_:18s} pearson={pearsonr(x[ok], labels[ok])[0]:+.3f}  spearman={spearmanr(x[ok], labels[ok])[0]:+.3f}")
rep.append("")
rep.append("diff-feature corr:")
for j, nm_ in enumerate(["diff_mean", "diff_cnt", "diff_x", "diff_y", "diff_xmin"]):
    rep.append(f"  {nm_:12s} pearson={pearsonr(Dtr[:, j], labels)[0]:+.3f}  spearman={spearmanr(Dtr[:, j], labels)[0]:+.3f}")
rep.append("")
rep.append("patch-PCA comp corr:")
for j in range(8):
    rep.append(f"  pc{j} pearson={pearsonr(Ptr_pca[:, j], labels)[0]:+.3f}")

with open(os.path.join(OUT_DIR, "v2_corr_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rep))
print("done")
