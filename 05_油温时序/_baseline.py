# -*- coding: utf-8 -*-
import numpy as np, os, time, traceback
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from _feat import build_features

work = os.path.dirname(os.path.abspath(__file__))
pkg = os.path.join(work,"学生包")
LOG = open(os.path.join(work,"_baseline_log.txt"),"w",encoding="utf-8")
def log(*a):
    LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()

try:
    trx = np.load(os.path.join(pkg,"train_x.npy"))
    try_ = np.load(os.path.join(pkg,"train_y.npy"))
    N=trx.shape[0]
    idx = np.arange(N)
    tr,va = train_test_split(idx, test_size=0.15, random_state=42)

    t0=time.time()
    Ftr = build_features(trx[tr])
    Fva = build_features(trx[va])
    log("feature build %.1fs shape %s"%(time.time()-t0,Ftr.shape))

    steps = [0,1,6,12,24,48,72,95]
    maes=[]
    for j in steps:
        Xtr=Ftr[:,j,:]; Xva=Fva[:,j,:]
        ytr=try_[tr,j]; yva=try_[va,j]
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31,
                              max_depth=-1, min_child_samples=30, subsample=0.9,
                              subsample_freq=1, colsample_bytree=0.85, reg_lambda=1.0,
                              n_jobs=8, verbose=-1, random_state=0)
        m.fit(Xtr,ytr)
        pred=m.predict(Xva)
        mae=np.abs(pred-yva).mean()
        maes.append(mae)
        log("step %3d MAE %.4f  (std y %.3f)"%(j,mae,yva.std()))
    log("mean MAE %.4f"%np.mean(maes))
    log("DONE")
except Exception as e:
    log("ERROR",repr(e)); log(traceback.format_exc())
finally:
    LOG.close()
