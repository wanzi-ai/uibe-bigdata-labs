# -*- coding: utf-8 -*-
"""
v2 model comparison with realistic CV:
  - blocked 5-fold (contiguous blocks)
  - temporal split: train 0-39, val 40-56
Models: Ridge (several alphas), LightGBM (regularized), ensemble.
"""
import os
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
import lightgbm as lgb

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
Xte = np.load(os.path.join(FEAT, "v2_Xte.npy"))

labels = np.zeros(57)
with open(os.path.join(BASE, "student_package", "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)


def make_ridge(alpha):
    return Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=alpha))])


def make_lgb(leaves=7, lr=0.06, n_est=120, mcs=5):
    return lgb.LGBMRegressor(
        n_estimators=n_est, learning_rate=lr, num_leaves=leaves,
        min_child_samples=mcs, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0,
        random_state=0, verbose=-1)


def blocked_cv(mk, X, y, k=5, reps=3):
    idx = np.arange(len(y))
    maes = []
    for s in range(reps):
        rng = np.random.RandomState(s)
        perm = rng.permutation(idx)
        folds = np.array_split(perm, k)
        for i in range(k):
            va = folds[i]
            tr = np.setdiff1d(idx, va)
            m = mk()
            m.fit(X[tr], y[tr])
            maes.append(np.abs(m.predict(X[va]) - y[va]).mean())
    return np.array(maes)


def temporal_split(mk, X, y):
    tr, va = np.arange(40), np.arange(40, 57)
    m = mk()
    m.fit(X[tr], y[tr])
    return np.abs(m.predict(X[va]) - y[va]).mean()


lines = []
candidates = {
    "ridge_a1": lambda: make_ridge(1.0),
    "ridge_a3": lambda: make_ridge(3.0),
    "ridge_a10": lambda: make_ridge(10.0),
    "ridge_a30": lambda: make_ridge(30.0),
    "lgb_7": lambda: make_lgb(7, 0.06, 120, 5),
    "lgb_15": lambda: make_lgb(15, 0.05, 150, 4),
    "lgb_7_deep_reg": lambda: make_lgb(7, 0.04, 200, 6),
}
for name, mk in candidates.items():
    b = blocked_cv(mk, Xtr, labels)
    t = temporal_split(mk, Xtr, labels)
    lines.append(f"{name:16s} blocked={b.mean():.4f}±{b.std():.4f}  temporal40/17={t:.4f}")

# ensemble: average of ridge_a10 + lgb_7 predictions
def ens_pred(X, y, Xq):
    p1 = make_ridge(10.0).fit(X, y).predict(Xq)
    p2 = make_lgb(7, 0.06, 120, 5).fit(X, y).predict(Xq)
    return 0.5 * p1 + 0.5 * p2

# CV for ensemble
idx = np.arange(57)
maes = []
rng = np.random.RandomState(7)
perm = rng.permutation(idx)
folds = np.array_split(perm, 5)
for i in range(5):
    va = folds[i]
    tr = np.setdiff1d(idx, va)
    pv = ens_pred(Xtr[tr], labels[tr], Xtr[va])
    maes.append(np.abs(pv - labels[va]).mean())
lines.append(f"{'ens_r10+lgb7':16s} blocked={np.mean(maes):.4f}±{np.std(maes):.4f}")

with open(os.path.join(FEAT, "v2_cv_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("done")
