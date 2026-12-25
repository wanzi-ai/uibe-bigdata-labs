# -*- coding: utf-8 -*-
"""FINAL: global model (step as feature) ensemble + light smoothing -> submission.csv"""
import numpy as np, os, time, traceback, csv
import lightgbm as lgb
from _feat2 import build
from scipy.ndimage import gaussian_filter1d
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_final_global_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()

PARAMS=dict(n_estimators=700,learning_rate=0.05,num_leaves=63,min_child_samples=40,
    subsample=0.8,subsample_freq=1,colsample_bytree=0.8,reg_lambda=2.0,
    n_jobs=8,verbose=-1)

def make_design(F, stepvec):
    return np.concatenate([F.reshape(-1,F.shape[2]), stepvec],axis=1).astype(np.float32)

try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float32)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float32)
    tex=np.load(os.path.join(pkg,"test_x.npy")).astype(np.float32)
    N=trx.shape[0]; M=tex.shape[0]
    t0=time.time()

    Ffull=build(trx); Ftest=build(tex)
    log("feat build %.1fs"%(time.time()-t0))
    sgn=np.arange(96,dtype=np.float32)
    Xfull=make_design(Ffull,np.repeat(sgn[None,:],N,axis=0).reshape(-1,1))
    Xtest=make_design(Ftest,np.repeat(sgn[None,:],M,axis=0).reshape(-1,1))
    yfull=try_.ravel()
    log("design %s %s"%(Xfull.shape,Xtest.shape))

    Pens=np.zeros((M,96),dtype=np.float64)
    for seed in [0,1,2]:
        ts=time.time()
        m=lgb.LGBMRegressor(**PARAMS,random_state=seed)
        m.fit(Xfull,yfull)
        Pens+=m.predict(Xtest).reshape(M,96)/3.0
        log("seed %d done %.1fs"%(seed,time.time()-ts))
    P=gaussian_filter1d(Pens,sigma=0.5,axis=1)
    log("pred stats min %.3f max %.3f mean %.3f"%(P.min(),P.max(),P.mean()))

    with open(os.path.join(pkg,"sample_submission.csv"),"r",encoding="utf-8-sig") as f:
        header=f.readline().rstrip("\n").rstrip("\r")
    out=os.path.join(work,"submission.csv")
    with open(out,"w",encoding="utf-8",newline="") as f:
        f.write(header+"\n")
        for i in range(M):
            f.write(str(i)+","+",".join("%.6f"%v for v in P[i])+"\n")
    log("wrote %s"%out)

    with open(out,"r",encoding="utf-8") as f:
        rows=list(csv.reader(f))
    log("verify rows %d cols %d header_cols %d allfinite %s"%(
        len(rows),len(rows[0]),len(header.split(',')),bool(np.isfinite(P).all())))
    assert len(rows)==M+1 and all(len(r)==97 for r in rows)
    log("DONE total %.1fs"%(time.time()-t0))
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
