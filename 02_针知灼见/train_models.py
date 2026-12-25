# -*- coding: utf-8 -*-
"""
Needle depth regression:
  features = geometry (25) + patch PCA (15)
  models   = Ridge, LightGBM (+ simple ensemble)
  CV       = random 5-fold x5 reps  AND  contiguous-block 5-fold (realistic for video)
"""
import os
import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
import lightgbm as lgb

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr_geom = np.load(os.path.join(FEAT, "Xtr_geom.npy"))
Ptr = np.load(os.path.join(FEAT, "Ptr.npy"))
Xte_geom = np.load(os.path.join(FEAT, "Xte_geom.npy"))
Pte = np.load(os.path.join(FEAT, "Pte.npy"))

labels = np.zeros(57)
with open(os.path.join(BASE, "student_package", "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)

# ----- assemble train matrix: geometry standardized + patch PCA -----
pca = PCA(n_components=15, random_state=0)
Ptr_pca = pca.fit_transform(Ptr)
Pte_pca = pca.transform(Pte)
print("patch PCA explained var:", np.round(pca.explained_variance_ratio_, 4))

Xtr = np.hstack([Xtr_geom, Ptr_pca])
Xte = np.hstack([Xte_geom, Pte_pca])

rnd = np.random.RandomState(42)


def make_ridge():
    return Pipeline([
        ("sc", StandardScaler()),
        ("rg", Ridge(alpha=3.0)),
    ])


def make_lgb():
    return lgb.LGBMRegressor(
        n_estimators=120, learning_rate=0.06, num_leaves=7,
        min_child_samples=5, subsample=0.9, subsample_freq=1,
        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0,
        random_state=0, verbose=-1,
    )


def cv_eval(model_fn, X, y, mode, seed=0):
    """Returns list of fold MAEs."""
    n = len(y)
    maes = []
    if mode == "random":
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, va in kf.split(X):
            m = model_fn()
            m.fit(X[tr], y[tr])
            maes.append(np.abs(m.predict(X[va]) - y[va]).mean())
    else:  # blocked: 5 contiguous folds
        idx = np.arange(n)
        folds = np.array_split(idx, 5)
        for i in range(5):
            va = folds[i]
            tr = np.setdiff1d(idx, va)
            m = model_fn()
            m.fit(X[tr], y[tr])
            maes.append(np.abs(m.predict(X[va]) - y[va]).mean())
    return maes


lines = []
for mode in ["random", "blocked"]:
    for name, fn in [("ridge", make_ridge), ("lgb", make_lgb)]:
        reps = [cv_eval(fn, Xtr, labels, mode, seed=s) for s in range(5)]
        all_maes = np.concatenate(reps)
        lines.append(f"{mode:8s} {name:6s}  MAE mean={all_maes.mean():.4f}  std={all_maes.std():.4f}")

# also geometry-only and patch-only ablations
Xtr_geom_only = Xtr_geom
Xtr_patch_only = Ptr_pca
for mode in ["random", "blocked"]:
    for src_name, XX in [("geom_only", Xtr_geom_only), ("patch_only", Xtr_patch_only)]:
        for name, fn in [("ridge", make_ridge), ("lgb", make_lgb)]:
            reps = [cv_eval(fn, XX, labels, mode, seed=s) for s in range(3)]
            all_maes = np.concatenate(reps)
            lines.append(f"{mode:8s} {src_name:10s} {name:6s}  MAE mean={all_maes.mean():.4f}  std={all_maes.std():.4f}")

lines.append("")
lines.append(f"PCA comps: {Ptr_pca.shape}")
lines.append(f"label stats: min={labels.min():.3f} max={labels.max():.3f} mean={labels.mean():.3f}")

with open(os.path.join(FEAT, "cv_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("done")
