# -*- coding: utf-8 -*-
"""Classical CV baseline (HOG + color + raw pixels) with cross-validation."""
import os, csv, itertools
import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from scipy.optimize import linear_sum_assignment

BASE = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116\student_package"
OUT = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116"

def load(split):
    folder = os.path.join(BASE, split)
    ids = []
    with open(os.path.join(BASE, "train.csv" if split == "train" else "sample_submission.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ids.append(r["image_id"])
    arr = np.stack([np.asarray(Image.open(os.path.join(folder, i + ".png")).convert("RGB"), dtype=np.float32) / 255. for i in ids])
    return ids, arr

def hog_features(imgs, cell=4, bins=9):
    gray = imgs.mean(axis=3)
    gx = sobel(gray, axis=2)
    gy = sobel(gray, axis=1)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) / np.pi * (bins / 2.)  # 0..bins
    ang = np.clip(ang, 0, bins - 1e-6).astype(int)
    n, h, w = gray.shape
    nc_y, nc_x = h // cell, w // cell
    hist = np.zeros((n, nc_y, nc_x, bins), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = yy // cell, xx // cell
    for b in range(bins):
        sel = (ang == b)
        contrib = mag * sel
        # accumulate into cells via bincount per sample
        flat_idx = cy * nc_x + cx
        for k in range(n):
            hist[k, :, :, b] = np.bincount(flat_idx.ravel(), weights=contrib[k].ravel(), minlength=nc_y*nc_x).reshape(nc_y, nc_x)
    # block normalization, 2x2 cells, stride 1
    feats = []
    eps = 1e-6
    for by in range(nc_y - 1):
        for bx in range(nc_x - 1):
            block = hist[:, by:by+2, bx:bx+2, :].reshape(n, -1)
            feats.append(block / (np.sqrt((block**2).sum(axis=1, keepdims=True)) + eps))
    return np.concatenate(feats, axis=1)

def color_features(imgs):
    n = imgs.shape[0]
    feats = []
    # global color histogram 8 bins per channel
    for c in range(3):
        h = np.stack([np.histogram(imgs[k, :, :, c], bins=8, range=(0, 1))[0] for k in range(n)]).astype(np.float32)
        feats.append(h / n)
    # spatial color means on 4x4 grid
    for c in range(3):
        g = imgs[:, :, :, c].reshape(n, 4, 8, 4, 8).mean(axis=(2, 4))
        feats.append(g.reshape(n, -1))
    return np.concatenate(feats, axis=1)

def features(imgs):
    raw = imgs.reshape(len(imgs), -1)
    return np.concatenate([hog_features(imgs), color_features(imgs), raw], axis=1)

def allocate_by_prior(proba, counts):
    """Assign exactly counts[c] items to class c maximizing total log-prob."""
    n, k = proba.shape
    slots = np.repeat(np.arange(k), counts)
    cost = -np.log(np.clip(proba, 1e-9, 1))
    # cost[i, slot] = -log p_i,class(slot)
    mat = cost[:, slots]
    r, c = linear_sum_assignment(mat)
    out = np.empty(n, dtype=int)
    out[r] = slots[c]
    return out

def main():
    tr_ids, tr = load("train")
    te_ids, te = load("test")
    with open(os.path.join(BASE, "train.csv"), encoding="utf-8-sig") as f:
        y = np.array([int(r["label"]) for r in csv.DictReader(f)])
    print("extracting features")
    Xtr = features(tr)
    Xte = features(te)
    np.savez(os.path.join(OUT, "_features.npz"), Xtr=Xtr, Xte=Xte, y=y, tr_ids=tr_ids, te_ids=te_ids)
    print("features", Xtr.shape, Xte.shape)
    # scale
    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr)
    Xte_s = sc.transform(Xte)
    pca = PCA(n_components=200, random_state=0).fit(Xtr_s)
    Xtr_p = pca.transform(Xtr_s)
    Xte_p = pca.transform(Xte_s)
    np.savez(os.path.join(OUT, "_features_pca.npz"), Xtr=Xtr_p, Xte=Xte_p, y=y)

    counts = np.bincount(y, minlength=10)
    test_counts = np.round(counts / counts.sum() * len(te_ids)).astype(int)
    test_counts[-1] += len(te_ids) - test_counts.sum()
    print("test counts", test_counts)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "svm_c1_g1": SVC(C=1, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=0),
        "svm_c10_g1": SVC(C=10, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=0),
        "lr_c1": LogisticRegression(C=1, max_iter=2000, class_weight="balanced"),
        "lr_c10": LogisticRegression(C=10, max_iter=2000, class_weight="balanced"),
    }
    lines = []
    for name, model in models.items():
        accs, f1s, f1a = [], [], []
        for itr, iva in skf.split(Xtr_p, y):
            model.fit(Xtr_p[itr], y[itr])
            pred = model.predict(Xtr_p[iva])
            proba = model.predict_proba(Xtr_p[iva])
            # assume validation class counts proportional to full counts
            vc = np.round(counts / counts.sum() * len(iva)).astype(int)
            vc[-1] += len(iva) - vc.sum()
            alloc = allocate_by_prior(proba, vc)
            accs.append(accuracy_score(y[iva], pred))
            f1s.append(f1_score(y[iva], pred, average="macro"))
            f1a.append(f1_score(y[iva], alloc, average="macro"))
        line = "%s acc %.4f macroF1 %.4f alloc %.4f" % (name, np.mean(accs), np.mean(f1s), np.mean(f1a))
        print(line)
        lines.append(line)
    open(os.path.join(OUT, "_baseline_result.txt"), "w", encoding="utf-8").write("\n".join(lines))

if __name__ == "__main__":
    main()
