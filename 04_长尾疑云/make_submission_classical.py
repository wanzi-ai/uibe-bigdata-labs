# -*- coding: utf-8 -*-
"""Fallback submission from augmented classical features + SVM."""
import os, csv
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from scipy.optimize import linear_sum_assignment

BASE = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116\student_package"
OUT = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116"

Fa = np.load(os.path.join(OUT, "_classical_aug.npy"))
d = np.load(os.path.join(OUT, "_features.npz"), allow_pickle=True)
Xte, y, te_ids = d["Xte"], d["y"], d["te_ids"]
n = len(y)
sc = StandardScaler().fit(Fa)
pca = PCA(n_components=200, random_state=0).fit(sc.transform(Fa))
Faug = pca.transform(sc.transform(Fa))
Fte = pca.transform(sc.transform(Xte))
m = SVC(C=1, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=0)
m.fit(Faug, np.tile(y, 4))
proba = m.predict_proba(Fte)
counts = np.bincount(y, minlength=10)
test_counts = np.round(counts / counts.sum() * len(te_ids)).astype(int)
test_counts[-1] += len(te_ids) - test_counts.sum()
slots = np.repeat(np.arange(10), test_counts)
r, c = linear_sum_assignment(-np.log(np.clip(proba, 1e-9, 1))[:, slots])
pred = np.empty(len(te_ids), dtype=int)
pred[r] = slots[c]
with open(os.path.join(BASE, "sample_submission.csv"), encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
for row, p, iid in zip(rows, pred, te_ids):
    assert row["image_id"] == iid
    row["label"] = str(int(p))
with open(os.path.join(OUT, "submission.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["image_id", "label"])
    w.writeheader()
    w.writerows(rows)
print("written", len(rows), test_counts)
