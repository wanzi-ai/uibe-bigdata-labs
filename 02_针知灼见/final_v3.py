# -*- coding: utf-8 -*-
"""Final: v3-physical model vs pc0, folds + test agreement."""
import os
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb
import json

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr_geom = np.load(os.path.join(FEAT, "v3_Xtr_geom.npy"))
Xte_geom = np.load(os.path.join(FEAT, "v3_Xte_geom.npy"))
Xtr_avg = np.load(os.path.join(FEAT, "v3_Xtr_avg.npy"))
Xte_avg = np.load(os.path.join(FEAT, "v3_Xte_avg.npy"))
with open(os.path.join(FEAT, "v3_geom_names.json")) as f:
    gnames = json.load(f)
with open(os.path.join(FEAT, "v2_geom_names.json")) as f:
    _ = f  # v2 names unused here

# pc0 from v2 patch PCA (unchanged - patches not recomputed)
Xtr_full = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
Xte_full = np.load(os.path.join(FEAT, "v2_Xte.npy"))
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
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    out = np.zeros_like(x)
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


def gc(name, avg):
    j = gnames.index(name)
    return (Xtr_avg if avg else Xtr_geom)[:, j], (Xte_avg if avg else Xte_geom)[:, j]


ridge_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1.0))])
lin_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", LinearRegression())])
lgb_mk = lambda: lgb.LGBMRegressor(n_estimators=100, learning_rate=0.08, num_leaves=7,
                                   min_child_samples=5, subsample=0.9, subsample_freq=1,
                                   colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0,
                                   random_state=0, verbose=-1)

# pc0 navg
pc0_tr = navg(Ptr_pca[:, 0]).reshape(-1, 1)
pc0_te = navg(Pte_pca[:, 0]).reshape(-1, 1)

# physical zavg v3
a_tr, a_te = gc("hd_y_min", True)
b_tr, b_te = gc("wire_y_mean", True)
ma, sa = a_tr.mean(), a_tr.std()
mb, sb = b_tr.mean(), b_tr.std()
zavg_tr = (((a_tr - ma) / sa + (b_tr - mb) / sb) / 2).reshape(-1, 1)
zavg_te = (((a_te - ma) / sa + (b_te - mb) / sb) / 2).reshape(-1, 1)

# physical 4: hd_y_min, wire_y_mean, sh_angle, hdtip_entry_dist (navg)
c_tr = gc("sh_angle", True)[0]
d_tr = gc("hdtip_entry_dist", True)[0]
c_te = gc("sh_angle", True)[1]
d_te = gc("hdtip_entry_dist", True)[1]
p4_tr = np.stack([a_tr, b_tr, c_tr, d_tr], axis=1)
p4_te = np.stack([a_te, b_te, c_te, d_te], axis=1)

FOLDS = {
    "A": (np.arange(40), np.arange(40, 57)),
    "B": (np.arange(25, 57), np.arange(0, 25)),
    "C": (np.arange(30), np.arange(30, 45)),
    "D": (np.concatenate([np.arange(15), np.arange(25, 57)]), np.arange(15, 25)),
    "E": (np.arange(0, 57, 2), np.arange(1, 57, 2)),
    "F": (np.arange(45), np.arange(45, 57)),
}

models = {
    "M1v3_zavg_lin": (zavg_tr, zavg_te, lin_mk),
    "M1v3_p4_ridge": (p4_tr, p4_te, ridge_mk),
    "M1v3_p4_lgb": (p4_tr, p4_te, lgb_mk),
    "Mpc0_lin": (pc0_tr, pc0_te, lin_mk),
}

lines = []
store = {}
for mname, (Xtr_c, Xte_c, mk) in models.items():
    row = [f"{mname:16s}"]
    tot = []
    for fname, (tr, va) in FOLDS.items():
        m = mk().fit(Xtr_c[tr], labels[tr])
        mae = np.abs(m.predict(Xtr_c[va]) - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
        tot.append(mae)
    row.append(f"avg={np.mean(tot):.3f}")
    lines.append("  ".join(row))
    store[mname] = mk().fit(Xtr_c, labels).predict(Xte_c)

# ensembles of stored test preds (fit each submodel on full train inside folds too)
def ens_fold_eval(keys, weights=None):
    row = [f"ens({'+'.join(k.split('_')[0] for k in keys)})"]
    tot = []
    for fname, (tr, va) in FOLDS.items():
        pv = np.zeros(len(va))
        for k in keys:
            Xtr_c, Xte_c, mk = models[k]
            pv += mk().fit(Xtr_c[tr], labels[tr]).predict(Xtr_c[va])
        pv /= len(keys)
        mae = np.abs(pv - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
        tot.append(mae)
    row.append(f"avg={np.mean(tot):.3f}")
    lines.append("  ".join(row))

ens_fold_eval(["M1v3_zavg_lin", "Mpc0_lin"])
ens_fold_eval(["M1v3_p4_ridge", "Mpc0_lin"])
ens_fold_eval(["M1v3_zavg_lin", "M1v3_p4_ridge", "Mpc0_lin"])

# test-set agreement
p1, p2 = store["M1v3_zavg_lin"], store["Mpc0_lin"]
lines.append("")
lines.append(f"test corr M1v3-vs-pc0: {np.corrcoef(p1, p2)[0,1]:.4f}")
lines.append(f"test mean M1v3={p1.mean():.3f} pc0={p2.mean():.3f}")
lines.append(f"test range M1v3=[{p1.min():.2f},{p1.max():.2f}] pc0=[{p2.min():.2f},{p2.max():.2f}]")
d1 = np.abs(np.diff(p1)).mean()
d2 = np.abs(np.diff(p2)).mean()
lines.append(f"mean|delta| M1v3={d1:.3f} pc0={d2:.3f} (train labels {np.abs(np.diff(labels)).mean():.3f})")

np.save(os.path.join(FEAT, "v3_model_test_preds.npy"), np.stack(list(store.values()), axis=0))
with open(os.path.join(FEAT, "v3_final_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("done")
