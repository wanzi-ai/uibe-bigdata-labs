# -*- coding: utf-8 -*-
"""
Feature extraction for needle depth regression.
Scene: fixed camera, needle handle held by hand, shaft enters skin ~ (1065, 520).
Features:
  - handle dark-blob centroid (scipy.ndimage.label)
  - bright metallic shaft pixels between handle and skin
  - distance handle -> fixed entry reference
  - orange wire stats
  - downsampled grayscale patch (for PCA later)
"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage
import json

ROOT = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package\student_package"
OUT_DIR = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package\features"
os.makedirs(OUT_DIR, exist_ok=True)

HANDLE_ROI = (1000, 350, 1360, 570)   # x0,y0,x1,y1 where handle lives
SHAFT_ROI = (990, 400, 1260, 585)     # where visible shaft lives (over skin)
WIRE_ROI = (1000, 340, 1500, 700)
PATCH_BOX = (1000, 330, 1400, 580)    # 400x250 patch
PATCH_SIZE = (80, 50)                 # downsample target (w,h)
ENTRY_REF = np.array([1065.0, 522.0]) # approx fixed skin entry point

def lum(arr):
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

def extract(path):
    im = Image.open(path)
    a = np.array(im).astype(np.float32)
    L = lum(a)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    feats = {}

    # ---------- handle: dark + copper blob ----------
    x0, y0, x1, y1 = HANDLE_ROI
    roiL = L[y0:y1, x0:x1]
    roiRGB = a[y0:y1, x0:x1]
    dark = roiL < 105
    # copper winding: darker orange
    rc, gc, bc = roiRGB[..., 0], roiRGB[..., 1], roiRGB[..., 2]
    copper = (rc > 100) & (rc - bc > 45) & (roiL < 165) & (rc - gc < 60)
    hmask = dark | copper
    lab, n = ndimage.label(hmask)
    if n > 0:
        sizes = ndimage.sum(hmask, lab, range(1, n + 1))
        # prefer blobs of reasonable size (winding is ~500-3000 px)
        best = int(np.argmax(sizes)) + 1
        ys, xs = np.where(lab == best)
        # weighted centroid using darkness
        hx, hy = xs.mean() + x0, ys.mean() + y0
        feats["handle_area"] = float(sizes[best - 1])
        feats["handle_x"] = float(hx)
        feats["handle_y"] = float(hy)
        feats["handle_y_min"] = float(ys.min() + y0)
        feats["handle_y_max"] = float(ys.max() + y0)
        feats["handle_x_min"] = float(xs.min() + x0)
        feats["handle_x_max"] = float(xs.max() + x0)
        # handle bottom-left tip (where shaft emerges): leftmost-bottom point
        i_left = np.argmin(xs)
        feats["handle_tip_x"] = float(xs[i_left] + x0)
        feats["handle_tip_y"] = float(ys[i_left] + y0)
    else:
        for k in ["handle_area", "handle_x", "handle_y", "handle_y_min", "handle_y_max",
                  "handle_x_min", "handle_x_max", "handle_tip_x", "handle_tip_y"]:
            feats[k] = np.nan

    hx = feats.get("handle_x", np.nan)
    hy = feats.get("handle_y", np.nan)

    # distances to fixed entry reference
    if not np.isnan(hx):
        d = np.hypot(hx - ENTRY_REF[0], hy - ENTRY_REF[1])
        feats["handle_entry_dist"] = float(d)
        feats["handle_entry_dx"] = float(hx - ENTRY_REF[0])
        feats["handle_entry_dy"] = float(hy - ENTRY_REF[1])

    # ---------- visible shaft: bright thin metallic pixels ----------
    sx0, sy0, sx1, sy1 = SHAFT_ROI
    sL = L[sy0:sy1, sx0:sx1]
    sRGB = a[sy0:sy1, sx0:sx1]
    mx = sRGB.max(axis=2)
    mn = sRGB.min(axis=2)
    bright = (sL > 185) & ((mx - mn) < 55)
    # restrict to left of / below handle to avoid fingers
    if not np.isnan(hx):
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
        bright &= (xx < hx - 5) | (yy > hy + 5)
    ys, xs = np.where(bright)
    feats["shaft_count"] = float(len(xs))
    if len(xs) > 3:
        pts = np.stack([xs + sx0, ys + sy0], axis=1).astype(np.float64)
        # shaft length = max pairwise extent along principal axis
        c = pts.mean(axis=0)
        p = pts - c
        u, s, vt = np.linalg.svd(p, full_matrices=False)
        proj = p @ vt[0]
        feats["shaft_len"] = float(proj.max() - proj.min())
        feats["shaft_y_mean"] = float(ys.mean() + sy0)
        feats["shaft_x_mean"] = float(xs.mean() + sx0)
        feats["shaft_y_min"] = float(ys.min() + sy0)
        feats["shaft_y_max"] = float(ys.max() + sy0)
        feats["shaft_x_min"] = float(xs.min() + sx0)
        feats["shaft_x_max"] = float(xs.max() + sx0)
    else:
        for k in ["shaft_len", "shaft_y_mean", "shaft_x_mean", "shaft_y_min",
                  "shaft_y_max", "shaft_x_min", "shaft_x_max"]:
            feats[k] = 0.0

    # ---------- wire (orange) ----------
    wx0, wy0, wx1, wy1 = WIRE_ROI
    wRGB = a[wy0:wy1, wx0:wx1]
    wr, wg, wb = wRGB[..., 0], wRGB[..., 1], wRGB[..., 2]
    wL = lum(wRGB)
    wire = (wr > 130) & (wr - wb > 60) & (wL > 90) & (wr - wg > 10) & (wg - wb > 10)
    ys, xs = np.where(wire)
    feats["wire_count"] = float(len(xs))
    if len(xs) > 3:
        feats["wire_x_mean"] = float(xs.mean() + wx0)
        feats["wire_y_mean"] = float(ys.mean() + wy0)
        feats["wire_y_min"] = float(ys.min() + wy0)
        feats["wire_y_max"] = float(ys.max() + wy0)
    else:
        feats["wire_x_mean"] = 0.0
        feats["wire_y_mean"] = 0.0
        feats["wire_y_min"] = 0.0
        feats["wire_y_max"] = 0.0

    # ---------- patch ----------
    patch = im.crop(PATCH_BOX).convert("L").resize(PATCH_SIZE, Image.BILINEAR)
    feats["_patch"] = np.array(patch, dtype=np.float32).flatten()

    return feats


def collect(split):
    if split == "train":
        img_dir = os.path.join(ROOT, "train", "images")
        ids = list(range(57))
    else:
        img_dir = os.path.join(ROOT, "test", "images")
        ids = list(range(300, 500))
    all_feats = []
    patches = []
    for i in ids:
        f = extract(os.path.join(img_dir, f"{i}.jpg"))
        patches.append(f.pop("_patch"))
        all_feats.append(f)
    names = sorted(all_feats[0].keys())
    X = np.array([[f[k] for k in names] for f in all_feats], dtype=np.float64)
    P = np.stack(patches)
    return names, X, P


names, Xtr, Ptr = collect("train")
names_te, Xte, Pte = collect("test")
assert names == names_te

np.save(os.path.join(OUT_DIR, "Xtr_geom.npy"), Xtr)
np.save(os.path.join(OUT_DIR, "Ptr.npy"), Ptr)
np.save(os.path.join(OUT_DIR, "Xte_geom.npy"), Xte)
np.save(os.path.join(OUT_DIR, "Pte.npy"), Pte)
with open(os.path.join(OUT_DIR, "names.json"), "w") as f:
    json.dump(names, f)

# quick correlation check with labels
labels = np.zeros(57)
with open(os.path.join(ROOT, "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        idx = int(nm.split(".")[0])
        labels[idx] = float(v)

report = []
report.append(f"geometry features: {Xtr.shape}, patch: {Ptr.shape}, test geom: {Xte.shape}")
report.append("")
report.append("feature correlation with depth (train):")
from scipy.stats import spearmanr, pearsonr
for j, nm_ in enumerate(names):
    x = Xtr[:, j]
    ok = np.isfinite(x)
    if ok.sum() < 10 or np.std(x[ok]) == 0:
        report.append(f"  {nm_:20s}  (degenerate)")
        continue
    pr = pearsonr(x[ok], labels[ok])[0]
    sr = spearmanr(x[ok], labels[ok])[0]
    report.append(f"  {nm_:20s}  pearson={pr:+.3f}  spearman={sr:+.3f}")

# check NaNs
report.append("")
report.append(f"NaN rows in Xtr: {int((~np.isfinite(Xtr).all(axis=1)).sum())}")
report.append(f"NaN rows in Xte: {int((~np.isfinite(Xte).all(axis=1)).sum())}")

with open(os.path.join(OUT_DIR, "corr_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("done")
