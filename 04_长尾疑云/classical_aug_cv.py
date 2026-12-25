# -*- coding: utf-8 -*-
"""Augmented classical-feature CV with group-aware folds."""
import os, csv
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score
from scipy.optimize import linear_sum_assignment
from baseline_cv import load, features, allocate_by_prior

OUT = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116"
BASE = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116\student_package"

tr_ids, tr = load("train")
with open(os.path.join(BASE, "train.csv"), encoding="utf-8-sig") as f:
    y = np.array([int(r["label"]) for r in csv.DictReader(f)])
imgs = np.concatenate([tr, tr[:, :, ::-1, :], np.roll(tr, 2, axis=1), np.roll(tr, -2, axis=1)], axis=0)
print("extract features for", len(imgs), "images")
F = features(imgs)
np.save(os.path.join(OUT, "_classical_aug.npy"), F)
sc = StandardScaler().fit(F)
pca = PCA(n_components=200, random_state=0).fit(sc.transform(F))
Fa = pca.transform(sc.transform(F))
n = len(y)
F0, Faug = Fa[:n], Fa
groups = np.arange(n)
counts = np.bincount(y, minlength=10)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
models = {
    "lr1": LogisticRegression(C=1, max_iter=3000, class_weight="balanced"),
    "lr10": LogisticRegression(C=10, max_iter=3000, class_weight="balanced"),
    "svc1": SVC(C=1, gamma="scale", class_weight="balanced", probability=True, random_state=0),
    "svc10": SVC(C=10, gamma="scale", class_weight="balanced", probability=True, random_state=0),
}
lines = []
for name, m in models.items():
    acc, f1, f1a = [], [], []
    for itr, iva in sgkf.split(F0, y, groups):
        sel = np.concatenate([itr + k*n for k in range(4)])
        m.fit(Faug[sel], np.tile(y, 4)[sel])
        pred = m.predict(F0[iva])
        proba = m.predict_proba(F0[iva])
        vc = np.round(counts / counts.sum() * len(iva)).astype(int)
        vc[-1] += len(iva) - vc.sum()
        alloc = allocate_by_prior(proba, vc)
        acc.append(accuracy_score(y[iva], pred))
        f1.append(f1_score(y[iva], pred, average="macro"))
        f1a.append(f1_score(y[iva], alloc, average="macro"))
    line = "%s acc %.4f f1 %.4f alloc %.4f" % (name, np.mean(acc), np.mean(f1), np.mean(f1a))
    print(line)
    lines.append(line)
open(os.path.join(OUT, "_classical_aug_cv.txt"), "w", encoding="utf-8").write("\n".join(lines))
