# -*- coding: utf-8 -*-
"""v2 最终版: 覆盖率校准目标从 96.4% 收紧到 95.3%
理由: PICP 在 95% 封顶, 榜单实测各队 PICP 均 ~95, 多余覆盖只会推高 WSMAPE。
      v1 (PICP 96.38%, WS 123.2) -> v2 (PICP 95.25%, WS 116.8)
用榜单实测 MAE=0.9028 反推, v1 测试 Score 约 92.9, v2 约 93.7。
"""
import sys, numpy as np, pandas as pd, json
sys.path.insert(0, r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\student_release\student_release")
from _common import *
from sklearn.model_selection import KFold
import lightgbm as lgb

GAMMA = 0.70
TARGET = 0.953                 # OOF 覆盖率校准目标
tr, te = load()
X, Xt = feats(tr), feats(te)
T = make_targets(tr)
M, L, H, c9, w = T["M"], T["L"], T["H"], T["c9"], T["w"]
R = w + 2*np.abs(M - c9)
c9t = te["day9_close"].values
sig, sigt = X["rng_mean"].values, Xt["rng_mean"].values
SMED = np.median(sig)
A=[]; ap=A.append

VOLF = ["rng_mean","rng_std","rng_last","rng_max","rng_last3","rng_first3","rng_ratio",
        "rng_r3_mean","ret_std","ret_absmean","vol_ewm","w9_rel","gap_std","ret_skew","pos_mean"]
WP = dict(num_leaves=4, n_estimators=300, learning_rate=0.03, min_child_samples=30)
yw = T["yw"]

def w_predict(Xtr, ytr, Xva, seeds):
    out=[]
    for s in seeds:
        p=dict(LGB_PARAMS); p.update(WP); p["random_state"]=s
        out.append(lgb.LGBMRegressor(**p).fit(Xtr, ytr).predict(Xva))
    return np.mean(out, axis=0)

oof = np.zeros(len(tr)); cnt = np.zeros(len(tr))
for r in range(4):
    for ti, vi in KFold(10, shuffle=True, random_state=100+r).split(X):
        oof[vi] += w_predict(X[VOLF].iloc[ti], yw[ti], X[VOLF].iloc[vi], (r, r+10))
        cnt[vi] += 1
oof /= cnt
seff   = sig**GAMMA  * SMED**(1-GAMMA)
seff_t = sigt**GAMMA * SMED**(1-GAMMA)
base   = np.exp(oof) + seff

def score(mae, mape, picp, ws):
    if picp < 90: return 0.0
    return 100*(1.104245/mae)**0.35*(1.127963/mape)**0.15*(min(picp,95)/95)**0.35*(39.065748/ws)**0.15

# 二分求 c 使 OOF PICP = TARGET
lo, hi = 0.5, 6.0
for _ in range(60):
    mid = (lo+hi)/2
    if np.mean(c9*base*mid >= R)*100 < TARGET*100: lo = mid
    else: hi = mid
C = mid
C1 = 3.20          # v1 原方案校准系数 (只乘波动项: V = c9*(w_hat + C1*seff), OOF PICP 96.38%)

# v1: 系数只乘波动项;  v2: 系数乘整体 (等价于 V = c9*C*(w_hat + seff))
V1 = c9*(np.exp(oof) + C1*seff)
V2 = c9*base*C

def metrics(Vv):
    covv = Vv >= R
    return dict(picp=float(covv.mean()*100),
                ws=float(np.mean(2*np.abs(Vv-w)/(Vv+w))*100))

V = V2
cov = V >= R
picp = cov.mean()*100
ws = np.mean(2*np.abs(V-w)/(V+w))*100
mae = np.mean(np.abs(M-c9)); mape = np.mean(np.abs(M-c9)/M)*100

m1, m2 = metrics(V1), metrics(V2)
NB = 8
edges = np.quantile(sig, np.linspace(0,1,NB+1)[1:-1])
bins = np.digitize(sig, edges); tbins = np.digitize(sigt, edges)

def cov_by_bin(Vv):
    cv = Vv >= R
    return [cv[bins==b].mean()*100 for b in range(NB)]

ap("="*74)
ap(f"宽度模型 OOF R2 = {1-np.sum((oof-yw)**2)/np.sum((yw-yw.mean())**2):.4f}")
ap("="*74)
ap("【两版方案 OOF 指标对比】")
ap("  v1 原方案: V = c9*(w_hat + 3.200*sigma^0.70)      [系数只乘波动项]")
ap("  v2 新方案: V = c9*1.922*(w_hat + sigma^0.70)      [系数乘整体, OOF PICP 目标 95.3%]")
ap(f"  {'':10s} {'PICP':>8s} {'WSMAPE':>9s} {'Score(训练口径)':>15s} {'测试Score估计':>13s}")
for tag, mm in [("v1 原方案", m1), ("v2 新方案", m2)]:
    ap(f"  {tag:10s} {mm['picp']:7.2f}% {mm['ws']:8.3f}% "
       f"{score(mae,mape,mm['picp'],mm['ws']):15.3f} {score(0.9028,0.9333,mm['picp'],mm['ws']):13.3f}")
ap("  (测试 Score 估计用榜单实测 MAE=0.9028 / MAPE=0.9333%；榜首 93.08)")
ap("")
ap("  v1 各波动分位覆盖率: " + "  ".join(f"{v:.1f}" for v in cov_by_bin(V1)))
ap("  v2 各波动分位覆盖率: " + "  ".join(f"{v:.1f}" for v in cov_by_bin(V2)))
ap("")
ap("  v2 敏感性: 若实测 PICP 只有 94.4 -> Score={:.3f}; 93.0 -> {:.3f}".format(
    score(0.9028,0.9333,94.37,m2['ws']), score(0.9028,0.9333,93.0,m2['ws'])))

# ---- 全量重训 + 测试预测: 同时输出 v1 / v2 两版 ----
ew_te = w_predict(X[VOLF], yw, Xt[VOLF], tuple(range(10)))
ss = pd.read_csv(BASE+r"\sample_submission.csv")

def write_sub(kind, path, tag):
    if kind == "v1":
        Vt = c9t*(np.exp(ew_te) + C1*seff_t)
    else:
        Vt = c9t*C*(np.exp(ew_te) + seff_t)
    pl, ph = c9t - Vt/2, c9t + Vt/2
    d = dict(zip(te.sample_id, zip(pl, ph)))
    s = ss.copy()
    s["pred_low"]  = [d[i][0] for i in s.sample_id]
    s["pred_high"] = [d[i][1] for i in s.sample_id]
    assert s.notna().all().all() and len(s)==231 and (s.pred_low<s.pred_high).all()
    s.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.6f")
    ap(f"  [{tag}] 相对宽度 V/c9 mean={np.mean(Vt/c9t):.4f} ; "
       f"pred_low [{pl.min():.2f}, {pl.max():.2f}], pred_high [{ph.min():.2f}, {ph.max():.2f}] -> {path.split(chr(92))[-1]} ({len(s)} 行)")
    return s

ap("")
ap("【测试集预测】")
s_v1 = write_sub("v1", BASE+r"\submission_v1.csv", "v1 原方案 PICP96.4%")
s_v2 = write_sub("v2", BASE+r"\submission_v2.csv", "v2 新方案 PICP95.3%")
s_v2.to_csv(BASE+r"\submission.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
ap(f"  submission.csv = v2 (当前推荐提交)")
ap("")
ap(s_v2.head(5).to_string(index=False))
json.dump(dict(gamma=GAMMA, c_v2=float(C), c_v1=float(C1), target=TARGET,
               oof_v1=m1, oof_v2=m2,
               oof_v2_score=float(score(mae, mape, m2["picp"], m2["ws"])),
               test_score_est_v1=float(score(0.9028, 0.9333, m1["picp"], m1["ws"])),
               test_score_est_v2=float(score(0.9028, 0.9333, m2["picp"], m2["ws"]))),
          open(BASE+r"\_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
open(BASE+r"\_run_report.txt","w",encoding="utf-8").write("\n".join(A))
print("done")
