# -*- coding: utf-8 -*-
"""Final model selection: small physical feature sets, multiple temporal folds."""
import os
import json
import numpy as np
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
import lightgbm as lgb

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
FEAT = os.path.join(BASE, "features")

Xtr_geom = np.load(os.path.join(FEAT, "v2_Xtr_geom.npy"))
Xtr_full = np.load(os.path.join(FEAT, "v2_Xtr.npy"))
with open(os.path.join(FEAT, "v2_geom_names.json")) as f:
    gnames = json.load(f)

# patch PCA (20 comps are last 20 cols of v2_Xtr)
Ptr_pca = Xtr_full[:, -20:]

labels = np.zeros(57)
with open(os.path.join(BASE, "student_package", "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        nm, v = line.split()
        labels[int(nm.split(".")[0])] = float(v)

def gcol(name, avg=False):
    j = gnames.index(name)
    return Xtr_full[:, j + (30 if avg else 0)]

# candidate matrices
cands = {}

# M1: z-avg of hd_y_min & wire_y_mean (raw and neighbor-avg)
for tag, avg in [("raw", False), ("navg", True)]:
    a, b = gcol("hd_y_min", avg), gcol("wire_y_mean", avg)
    za = (a - a.mean()) / a.std()
    zb = (b - b.mean()) / b.std()
    cands[f"M1_zavg_{tag}"] = ((za + zb) / 2)[:, None]

# M2: ridge on 4 physical features
for tag, avg in [("raw", False), ("navg", True)]:
    cols = [gcol(n, avg) for n in ["hd_y_min", "wire_y_mean", "sh_angle", "hd_entry_dist"]]
    cands[f"M2_ridge4_{tag}"] = np.stack(cols, axis=1)

# M3: ridge on 2 features
for tag, avg in [("raw", False), ("navg", True)]:
    cols = [gcol(n, avg) for n in ["hd_y_min", "wire_y_mean"]]
    cands[f"M3_ridge2_{tag}"] = np.stack(cols, axis=1)

# M4: pc0 alone
cands["M4_pc0"] = Ptr_pca[:, :1]
# M5: pc0+pc1
cands["M5_pc01"] = Ptr_pca[:, :2]
# M6: physical 4 + pc0
cands["M6_ridge4+pc0"] = np.hstack([cands["M2_ridge4_navg"], Ptr_pca[:, :1]])

ridge_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1.0))])
lin_mk = lambda: Pipeline([("sc", StandardScaler()), ("rg", LinearRegression())])
lgb_mk = lambda: lgb.LGBMRegressor(n_estimators=100, learning_rate=0.08, num_leaves=7,
                                   min_child_samples=5, subsample=0.9, subsample_freq=1,
                                   colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0,
                                   random_state=0, verbose=-1)

FOLDS = {
    "A": (np.arange(40), np.arange(40, 57)),
    "B": (np.arange(25, 57), np.arange(0, 25)),
    "C": (np.arange(30), np.arange(30, 45)),
    "D": (np.concatenate([np.arange(15), np.arange(25, 57)]), np.arange(15, 25)),
    "E": (np.arange(0, 57, 2), np.arange(1, 57, 2)),
    "F": (np.arange(45), np.arange(45, 57)),
}

lines = []
for mname, X in cands.items():
    mk = lin_mk if mname.startswith("M1") or mname.startswith("M4") else ridge_mk
    row = [f"{mname:18s}"]
    tot = []
    for fname, (tr, va) in FOLDS.items():
        m = mk().fit(X[tr], labels[tr])
        mae = np.abs(m.predict(X[va]) - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
        tot.append(mae)
    row.append(f"avg={np.mean(tot):.3f}")
    lines.append("  ".join(row))

lines.append("")
# lgb variants on the physical sets
for mname in ["M2_ridge4_navg", "M3_ridge2_navg", "M1_zavg_navg"]:
    X = cands[mname]
    row = [f"lgb({mname:16s})"]
    tot = []
    for fname, (tr, va) in FOLDS.items():
        m = lgb_mk().fit(X[tr], labels[tr])
        mae = np.abs(m.predict(X[va]) - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
        tot.append(mae)
    row.append(f"avg={np.mean(tot):.3f}")
    lines.append("  ".join(row))

lines.append("")
# ensemble lin+lgb for best sets
for mname in ["M1_zavg_navg", "M2_ridge4_navg", "M3_ridge2_navg"]:
    X = cands[mname]
    row = [f"ens({mname:15s})"]
    tot = []
    for fname, (tr, va) in FOLDS.items():
        p1 = ridge_mk().fit(X[tr], labels[tr]).predict(X[va])
        p2 = lgb_mk().fit(X[tr], labels[tr]).predict(X[va])
        mae = np.abs(0.5 * p1 + 0.5 * p2 - labels[va]).mean()
        row.append(f"{fname}={mae:.3f}")
        tot.append(mae)
    row.append(f"avg={np.mean(tot):.3f}")
    lines.append("  ".join(row))

# pc0 single-feature temporal check
from scipy.stats import linregress
sl, ic, r, p, se = linregress(Ptr_pca[:40, 0], labels[:40])
maeA = np.abs(sl * Ptr_pca[40:, 0] + ic - labels[40:]).mean()
lines.append(f"pc0 single-feature: r(0-39)={r:+.3f} foldA={maeA:.3f}")

with open(os.path.join(FEAT, "final_select_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("done")
