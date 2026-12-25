# -*- coding: utf-8 -*-
import numpy as np, os, time, traceback
import lightgbm as lgb
from _feat2 import build
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_val2_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()
try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float32)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float32)
    N=trx.shape[0]
    rng=np.random.default_rng(42); perm=rng.permutation(N)
    nva=2000; tr=perm[nva:]; va=perm[:nva]
    t0=time.time()
    Ftr=build(trx[tr]); Fva=build(trx[va])
    log("feat %.1fs %s"%(time.time()-t0,Ftr.shape))
    steps=[0,1,12,24,48,72,95]
    preds=np.zeros((len(va),96),dtype=np.float64)
    for j in steps:
        m=lgb.LGBMRegressor(n_estimators=700,learning_rate=0.04,num_leaves=31,
            min_child_samples=25,subsample=0.9,subsample_freq=1,colsample_bytree=0.85,
            reg_lambda=1.0,n_jobs=8,verbose=-1,random_state=0)
        m.fit(Ftr[:,j,:],try_[tr,j])
        preds[:,j]=m.predict(Fva[:,j,:])
        log("step %d MAE %.4f"%(j,np.abs(preds[:,j]-try_[va,j]).mean()))
    log(" sampled MAE %.4f"%np.abs(preds[:,steps]-try_[va][:,steps]).mean())
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
