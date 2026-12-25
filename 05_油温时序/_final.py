# -*- coding: utf-8 -*-
"""Final: train per-step LGBM on full train, predict test, write submission in sample format."""
import numpy as np, os, time, traceback, csv
import lightgbm as lgb
from _feat2 import build
from scipy.ndimage import gaussian_filter1d
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_final_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()

PARAMS=dict(n_estimators=700,learning_rate=0.04,num_leaves=31,min_child_samples=25,
    subsample=0.9,subsample_freq=1,colsample_bytree=0.85,reg_lambda=1.0,
    n_jobs=8,verbose=-1,random_state=0)

try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float32)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float32)
    tex=np.load(os.path.join(pkg,"test_x.npy")).astype(np.float32)
    N=trx.shape[0]
    t0=time.time()

    # ---- internal validation for smoothing decision (first 24 steps) ----
    rng=np.random.default_rng(7); perm=rng.permutation(N)
    nva=1500; tr=perm[nva:]; va=perm[:nva]
    Ftr=build(trx[tr]); Fva=build(trx[va])
    Pv=np.zeros((len(va),96),dtype=np.float64)
    for j in range(24):
        m=lgb.LGBMRegressor(**PARAMS)
        m.fit(Ftr[:,j,:],try_[tr,j]); Pv[:,j]=m.predict(Fva[:,j,:])
    log("val raw MAE(first24) %.4f"%np.abs(Pv[:,:24]-try_[va,:24]).mean())
    for sig in [0.5,0.8,1.0,1.5]:
        Ps=gaussian_filter1d(Pv,sigma=sig,axis=1)
        log("val smooth %.1f MAE(first24) %.4f"%(sig,np.abs(Ps[:,:24]-try_[va,:24]).mean()))
    del Ftr,Fva,Pv

    # ---- full train ----
    t1=time.time()
    Ffull=build(trx); Ftest=build(tex)
    log("feat build %.1fs"%(time.time()-t1))
    P=np.zeros((tex.shape[0],96),dtype=np.float64)
    for j in range(96):
        m=lgb.LGBMRegressor(**PARAMS)
        m.fit(Ffull[:,j,:],try_[:,j]); P[:,j]=m.predict(Ftest[:,j,:])
        if (j+1)%16==0: log("trained step %d (%.1fs)"%(j+1,time.time()-t1))
    log("pred stats min %.3f max %.3f mean %.3f"%(P.min(),P.max(),P.mean()))

    # ---- write submission ----
    sub=os.path.join(pkg,"sample_submission.csv")
    with open(sub,"r",encoding="utf-8-sig") as f:
        header=f.readline().rstrip("\n").rstrip("\r")
    out=os.path.join(work,"submission.csv")
    with open(out,"w",encoding="utf-8",newline="") as f:
        f.write(header+"\n")
        for i in range(P.shape[0]):
            f.write(str(i)+","+",".join("%.6f"%v for v in P[i])+"\n")
    log("wrote %s"%out)

    # ---- verify ----
    with open(out,"r",encoding="utf-8") as f:
        rows=list(csv.reader(f))
    log("verify rows %d cols %d header_cols %d"%(len(rows),len(rows[0]),len(header.split(','))))
    assert len(rows)==tex.shape[0]+1
    assert all(len(r)==97 for r in rows)
    assert all(np.isfinite(P).all() for _ in [0])
    log("DONE total %.1fs"%(time.time()-t0))
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
