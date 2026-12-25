# -*- coding: utf-8 -*-
"""Compare: per-step LGBM variants + smoothing; check residual structure."""
import numpy as np, os, time, traceback
import lightgbm as lgb
from _feat2 import build
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_val3_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()
try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float32)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float32)
    N=trx.shape[0]
    rng=np.random.default_rng(42); perm=rng.permutation(N)
    nva=2000; tr=perm[nva:]; va=perm[:nva]
    t0=time.time()
    Ftr=build(trx[tr]); Fva=build(trx[va])
    log("feat %.1fs"%(time.time()-t0))

    # A: default per-step
    def run(params, name, use_all=False):
        steps=range(96)
        P=np.zeros((len(va),96),dtype=np.float64)
        for j in steps:
            m=lgb.LGBMRegressor(**params)
            m.fit(Ftr[:,j,:],try_[tr,j])
            P[:,j]=m.predict(Fva[:,j,:])
        mae=np.abs(P-try_[va]).mean()
        log("%s MAE %.4f (%.1fs)"%(name,mae,time.time()-t0))
        return P

    base=dict(n_estimators=600,learning_rate=0.04,num_leaves=31,min_child_samples=25,
              subsample=0.9,subsample_freq=1,colsample_bytree=0.85,reg_lambda=1.0,
              n_jobs=8,verbose=-1,random_state=0)
    P1=run(base,"A default")

    # smoothing analysis: P1 vs y
    from scipy.ndimage import gaussian_filter1d
    for sig in [0.5,1,1.5,2,3]:
        Ps=gaussian_filter1d(P1,sigma=sig,axis=1)
        log("smooth sigma %.1f MAE %.4f"%(sig,np.abs(Ps-try_[va]).mean()))
    # residual autocorrelation
    r=try_[va]-P1
    ac=np.mean([np.corrcoef(r[:,t],r[:,t+1])[0,1] for t in range(95)])
    log("residual lag1 corr %.4f"%ac)
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
