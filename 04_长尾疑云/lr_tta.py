# -*- coding: utf-8 -*-
"""Quick LR TTA tuning on deep features."""
import os, sys, csv
sys.path.insert(0, r"C:\Users\dell\.workbuddy\binaries\python\envs\ort310")
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from scipy.optimize import linear_sum_assignment
from deep_pipeline import load_ids, OUT, BASE, allocate_by_prior

d = np.load(os.path.join(OUT, "_deep_feats.npz"), allow_pickle=True)
ftr, fte, faug, y = d["ftr"], d["fte"], d["faug"], d["y"]
n = len(y)
fteflip = np.load(os.path.join(OUT, "_deep_fteflip.npy"))
sc = StandardScaler().fit(faug)
Ftr, Ftrflip, Faug = sc.transform(ftr), sc.transform(faug[n:2*n]), sc.transform(faug)
Fte, Fteflip = sc.transform(fte), sc.transform(fteflip)
y_aug = np.tile(y, 4)
counts = np.bincount(y, minlength=10)
test_counts = np.round(counts / counts.sum() * len(Fte)).astype(int)
test_counts[-1] += len(Fte) - test_counts.sum()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lines = []
best = None
for C in [0.03, 0.1, 0.3, 1, 3, 10, 30]:
    for cw in [None, "balanced"]:
        accs, f1a = [], []
        for itr, iva in skf.split(Ftr, y):
            sel = np.concatenate([itr + k*n for k in range(4)])
            m = LogisticRegression(C=C, max_iter=3000, class_weight=cw, random_state=0)
            m.fit(Faug[sel], y_aug[sel])
            p = (m.predict_proba(Ftr[iva]) + m.predict_proba(Ftrflip[iva])) / 2
            vc = np.round(counts / counts.sum() * len(iva)).astype(int)
            vc[-1] += len(iva) - vc.sum()
            alloc = allocate_by_prior(p, vc)
            accs.append(accuracy_score(y[iva], alloc))
            f1a.append(f1_score(y[iva], alloc, average="macro"))
        line = "C=%s cw=%s acc %.4f allocF1 %.4f" % (C, cw, np.mean(accs), np.mean(f1a))
        print(line)
        lines.append(line)
        if best is None or np.mean(f1a) > best[0]:
            best = (np.mean(f1a), C, cw)
open(os.path.join(OUT, "_lr_tta_cv.txt"), "w", encoding="utf-8").write("\n".join(lines))
print("BEST", best)
# write submission with best config
_, C, cw = best
m = LogisticRegression(C=C, max_iter=3000, class_weight=cw, random_state=0)
m.fit(Faug, y_aug)
p = (m.predict_proba(Fte) + m.predict_proba(Fteflip)) / 2
pred = allocate_by_prior(p, test_counts)
tr, te = load_ids()
with open(os.path.join(BASE, "sample_submission.csv"), encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
for r, pr in zip(rows, pred):
    r["label"] = str(int(pr))
with open(os.path.join(OUT, "submission.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["image_id", "label"])
    w.writeheader()
    w.writerows(rows)
print("wrote submission", test_counts)
