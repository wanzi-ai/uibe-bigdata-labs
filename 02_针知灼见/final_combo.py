# -*- coding: utf-8 -*-
"""Final head-to-head: M1+pc0 combos, then generate test predictions + consistency check."""
import os
import json
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr_full = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
Xte_full = np.load(os.path.join(FEAT, "v2_Xte.npy"))
with open(os.path.join(FEAT, "v2_geom_names.json")) as f:
    gnames = json.load(f)

Ptr_pca = Xtr_full[:, -20:]
Pte_pca = Xte_full[:, -20:]

labels = np.zeros(57)
with open(os.path.join(BASE, "student_package", "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)


def navg(x):
    x = np.asarray(x)
    n = len(x)
    out = np.zeros_like(x, dtype=np.float64)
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


def gcol(name, X, avg):
    j = gnames.index(name)
    x = X[:, j + (30 if avg else 0)]
    return x


def build_zavg(X, avg):
    a = gcol("hd_y_min", X, avg)
    b = gcol("wire_y_mean", X, avg)
    # standardize using TRAIN statistics (fixed transform for test)
    return a, b


# train-based standardization constants
a_tr = gcol("hd_y_min", Xtr_full, True)
b_tr = gcol("wire_y_mean", Xtr_full, True)
ma, sa = a_tr.mean(), a_tr.std()
mb, sb = b_tr.mean(), b_tr.std()

def zavg(X, avg=True):
    a = gcol("hd_y_min", X, avg)
    b = gcol("wire_y_mean", X, avg)
    return ((a - ma) / sa + (b - mb) / sb) / 2

zavg_tr = zavg(Xtr_full).reshape(-1, 1)
zavg_te = zavg(Xte_full).reshape(-1, 1)

ridge_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1.0))])
lin_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", LinearRegression())])
lgb_mk = lambda: lgb.LGBMRegressor(n_estimators=100, learning_rate=0.08, num_leaves=7,
                                   min_child_samples=5, subsample=0.9, subsample_freq=1,
                                   colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0,
                                   random_state=0, verbose=-1)

# navg pc0
pc0_tr = navg(Ptr_pca[:, 0]).reshape(-1, 1)
pc0_te = navg(Pte_pca[:, 0]).reshape(-1, 1)

FOLDS = {
    "A": (np.arange(40), np.arange(40, 57)),
    "B": (np.arange(25, 57), np.arange(0, 25)),
    "C": (np.arange(30), np.arange(30, 45)),
    "D": (np.concatenate([np.arange(15), np.arange(25, 57)]), np.arange(15, 25)),
    "E": (np.arange(0, 57, 2), np.arange(1, 57, 2)),
    "F": (np.arange(45), np.arange(45, 57)),
}

combos = {
    "lin_zavg+pc0": (np.hstack([zavg_tr, pc0_tr]), np.hstack([zavg_te, pc0_te]), lin_mk),
    "ridge_zavg+pc0": (np.hstack([zavg_tr, pc0_tr]), np.hstack([zavg_te, pc0_te]), ridge_mk),
    "avg-of-two-lin": (None, None, "special"),  # mean of separate linear models
    "ridge_zavg+pc0+lgb": (np.hstack([zavg_tr, pc0_tr]), np.hstack([zavg_te, pc0_te]), "ens3"),
}

lines = []
preds_store = {}
for cname, (Xtr_c, Xte_c, mk) in combos.items():
    row = [f"{cname:20s}"]
    tot = []
    for fname, (tr, va) in FOLDS.items():
        if mk == "special":
            p1 = lin_mk().fit(zavg_tr[tr], labels[tr]).predict(zavg_tr[va])
            p2 = lin_mk().fit(pc0_tr[tr], labels[tr]).predict(pc0_tr[va])
            pv = 0.5 * p1 + 0.5 * p2
        elif mk == "ens3":
            p1 = ridge_mk().fit(Xtr_c[tr], labels[tr]).predict(Xtr_c[va])
            p2 = lgb_mk().fit(Xtr_c[tr], labels[tr]).predict(Xtr_c[va])
            pv = 0.5 * p1 + 0.5 * p2
        else:
            pv = mk().fit(Xtr_c[tr], labels[tr]).predict(Xtr_c[va])
        mae = np.abs(pv - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
        tot.append(mae)
    row.append(f"avg={np.mean(tot):.3f}")
    lines.append("  ".join(row))
    # store full-train predictions for test
    if mk == "special":
        p1 = lin_mk().fit(zavg_tr, labels).predict(zavg_te)
        p2 = lin_mk().fit(pc0_tr, labels).predict(pc0_te)
        preds_store[cname] = 0.5 * p1 + 0.5 * p2
    elif mk == "ens3":
        p1 = ridge_mk().fit(Xtr_c, labels).predict(Xte_c)
        p2 = lgb_mk().fit(Xtr_c, labels).predict(Xte_c)
        preds_store[cname] = 0.5 * p1 + 0.5 * p2
    else:
        preds_store[cname] = mk().fit(Xtr_c, labels).predict(Xte_c)

# consistency between M1-only and pc0-only on test
p_m1 = lin_mk().fit(zavg_tr, labels).predict(zavg_te)
p_pc0 = lin_mk().fit(pc0_tr, labels).predict(pc0_te)
lines.append("")
lines.append(f"test pred corr M1-vs-pc0: {np.corrcoef(p_m1, p_pc0)[0,1]:.4f}")
lines.append(f"test pred mean M1={p_m1.mean():.3f} pc0={p_pc0.mean():.3f}")
lines.append(f"test pred range M1=[{p_m1.min():.2f},{p_m1.max():.2f}] pc0=[{p_pc0.min():.2f},{p_pc0.max():.2f}]")
lines.append(f"train label mean={labels.mean():.3f} range=[{labels.min():.2f},{labels.max():.2f}]")

np.save(os.path.join(FEAT, "test_preds_variants.npy"),
        np.stack([preds_store[c] for c in combos], axis=0))
with open(os.path.join(FEAT, "final_combo_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("done")
