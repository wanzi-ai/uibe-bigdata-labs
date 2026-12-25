# -*- coding: utf-8 -*-
"""Global model: flatten (sample,step) pairs, step index as feature, single LGBM."""
import numpy as np, os, time, traceback
import lightgbm as lgb
from _feat2 import build
from scipy.ndimage import gaussian_filter1d
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_global_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()
try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float32)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float32)
    N=trx.shape[0]
    rng=np.random.default_rng(42); perm=rng.permutation(N)
    nva=2000; tr=perm[nva:]; va=perm[:nva]

    t0=time.time()
    Ftr=build(trx[tr]); Fva=build(trx[va])
    log("feat %.1fs shape %s"%(time.time()-t0,Ftr.shape))

    ntr=len(tr); nva2=len(va)
    # build global design
    step_feat_tr=np.repeat(np.arange(96)[None,:],ntr,axis=0).reshape(-1,1).astype(np.float32)
    step_feat_va=np.repeat(np.arange(96)[None,:],nva2,axis=0).reshape(-1,1).astype(np.float32)
    Xtr=np.concatenate([Ftr.reshape(-1,Ftr.shape[2]), step_feat_tr],axis=1)
    Xva=np.concatenate([Fva.reshape(-1,Fva.shape[2]), step_feat_va],axis=1)
    ytr=try_[tr].ravel(); yva=try_[va].ravel()
    log("global design %s %s"%(Xtr.shape,Xva.shape))

    t1=time.time()
    m=lgb.LGBMRegressor(n_estimators=800,learning_rate=0.05,num_leaves=63,
        min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,
        reg_lambda=2.0,n_jobs=8,verbose=-1,random_state=0)
    m.fit(Xtr,ytr)
    log("train %.1fs"%(time.time()-t1))
    P=m.predict(Xva).reshape(nva2,96)
    log("global MAE %.4f"%np.abs(P-yva.reshape(nva2,96)).mean())
    for sig in [0.5,1.0,1.5,2.0]:
        Ps=gaussian_filter1d(P,sigma=sig,axis=1)
        log("smooth %.1f MAE %.4f"%(sig,np.abs(Ps-try_[va]).mean()))
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
