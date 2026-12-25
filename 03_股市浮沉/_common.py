# -*- coding: utf-8 -*-
"""Shared: feature engineering + models + CV utilities."""
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\student_release\student_release"
DAYS = 9

def load():
    tr = pd.read_csv(BASE + r"\train.csv")
    te = pd.read_csv(BASE + r"\test.csv")
    return tr, te

def feats(df):
    o = df[[f"day{d}_open" for d in range(1, DAYS + 1)]].values
    h = df[[f"day{d}_high" for d in range(1, DAYS + 1)]].values
    l = df[[f"day{d}_low" for d in range(1, DAYS + 1)]].values
    c = df[[f"day{d}_close" for d in range(1, DAYS + 1)]].values
    m = df[[f"day{d}_midpoint" for d in range(1, DAYS + 1)]].values
    c9 = c[:, -1][:, None]
    F = {}
    # 每日 OHLC 相对 c9 的对数位置 (尺度不变)
    for i in range(DAYS):
        d = i + 1
        F[f"lo{d}"] = np.log(o[:, i] / c9[:, 0])
        F[f"lh{d}"] = np.log(h[:, i] / c9[:, 0])
        F[f"ll{d}"] = np.log(l[:, i] / c9[:, 0])
        F[f"lc{d}"] = np.log(c[:, i] / c9[:, 0])
        F[f"lm{d}"] = np.log(m[:, i] / c9[:, 0])
    # 日收益
    prev = np.column_stack([c[:, 0], c[:, :-1]])
    ret = np.log(c / prev)
    gap = np.log(o / prev)
    rng = np.log(h / l)
    up = np.log(h / o); dn = np.log(o / l)
    pos = (c - l) / (h - l + 1e-12)          # 收盘在日内区间的位置
    retc = np.log(c / o)
    for i in range(DAYS):
        d = i + 1
        F[f"ret{d}"] = ret[:, i]
        F[f"gap{d}"] = gap[:, i]
        F[f"rng{d}"] = rng[:, i]
        F[f"pos{d}"] = pos[:, i]
        F[f"retc{d}"] = retc[:, i]
        F[f"up{d}"] = up[:, i]
        F[f"dn{d}"] = dn[:, i]
    # 聚合
    F["ret_mean"] = ret.mean(1); F["ret_std"] = ret.std(1)
    F["ret_last3"] = ret[:, -3:].mean(1); F["ret_first3"] = ret[:, :3].mean(1)
    F["ret_sum"] = ret.sum(1)
    F["ret_absmean"] = np.abs(ret).mean(1)
    F["ret_skew"] = pd.DataFrame(ret).skew(axis=1).values
    F["ret_kurt"] = pd.DataFrame(ret).kurt(axis=1).values
    F["rng_mean"] = rng.mean(1); F["rng_std"] = rng.std(1)
    F["rng_last"] = rng[:, -1]; F["rng_max"] = rng.max(1); F["rng_min"] = rng.min(1)
    F["rng_last3"] = rng[:, -3:].mean(1); F["rng_first3"] = rng[:, :3].mean(1)
    F["rng_ratio"] = F["rng_last3"] / (F["rng_first3"] + 1e-9)
    F["rng_r3_mean"] = rng[:, -3:].mean(1) / (rng.mean(1) + 1e-9)
    F["gap_mean"] = gap.mean(1); F["gap_std"] = gap.std(1); F["gap_last"] = gap[:, -1]
    F["pos_mean"] = pos.mean(1); F["pos_last"] = pos[:, -1]
    F["updn"] = (ret > 0).sum(1).astype(float)
    F["trend"] = np.log(c9[:, 0] / c[:, 0])
    # 最近 3 天收盘 vs c9 的偏离
    F["c_dev3"] = np.log(c[:, -4] / c9[:, 0])
    F["m_dev3"] = np.log(m[:, -4] / c9[:, 0])
    # 平滑波动率
    F["vol_ewm"] = pd.DataFrame(ret).ewm(alpha=0.4, axis=1).std().values[:, -1]
    # c9 在当日区间位置 + 当日振幅
    F["w9_rel"] = (h[:, -1] - l[:, -1]) / c9[:, 0]
    F["pos9"] = pos[:, -1]
    F["c_over_m9"] = np.log(c[:, -1] / m[:, -1])
    # 最高/最低价的相对极值
    F["h9_vs_max"] = np.log(h[:, -1] / h.max(1))
    F["l9_vs_min"] = np.log(l[:, -1] / l.min(1))
    F["h9_vs_maxm"] = np.log(m[:, -1] / m.max(1))
    F["l9_vs_minm"] = np.log(m[:, -1] / m.min(1))
    X = pd.DataFrame(F).replace([np.inf, -np.inf], 0).fillna(0)
    return X

def make_targets(df):
    c9 = df["day9_close"].values
    L = df["target_low"].values; H = df["target_high"].values; M = df["target_midpoint"].values
    return {"ymid": np.log(M / c9), "yw": np.log((H - L) / c9),
            "yl": np.log(L / c9), "yh": np.log(H / c9),
            "M": M, "L": L, "H": H, "c9": c9, "w": H - L}

LGB_PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=7,
                  min_child_samples=25, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.5, reg_lambda=3.0, n_estimators=400,
                  verbose=-1, n_jobs=4, random_state=0)

def fit_predict(Xtr, ytr, Xva, seed=0, kind="both"):
    p = dict(LGB_PARAMS); p["random_state"] = seed
    m1 = lgb.LGBMRegressor(**p).fit(Xtr, ytr)
    pl = m1.predict(Xva)
    if kind == "lgb":
        return pl
    sc = StandardScaler().fit(Xtr)
    m2 = Ridge(alpha=20.0).fit(sc.transform(Xtr), ytr)
    pr = m2.predict(sc.transform(Xva))
    return 0.7 * pl + 0.3 * pr
