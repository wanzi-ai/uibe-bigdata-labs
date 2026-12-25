# -*- coding: utf-8 -*-
"""Analytic 1st-order thermal recursion: T_{t+1}=rho*T_t+(1-rho)*(c0+a.x_t), with free T0."""
import numpy as np, os, time, traceback
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_physlin_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()

def mode_state(x):
    v5=x[:,:,4]; out=np.empty_like(v5); cur=v5[:,0].copy()
    for t in range(v5.shape[1]):
        cur=np.where(v5[:,t]!=0,v5[:,t],cur); out[:,t]=cur
    return out

def ewma(x,rho):
    out=np.empty_like(x,dtype=np.float64); out[:,0,:]=(1-rho)*x[:,0,:]
    for t in range(1,x.shape[1]): out[:,t,:]=rho*out[:,t-1,:]+(1-rho)*x[:,t,:]
    return out

try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float32)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float32)
    N=trx.shape[0]
    ms=mode_state(trx)
    x=np.concatenate([trx[:,:,0:4],ms[:,:,None],trx[:,:,5:6],np.ones((N,168,1),dtype=np.float32)],axis=2)  # 7 ch
    rng=np.random.default_rng(0); perm=rng.permutation(N)
    ntr=10000; nva=2000
    tr=perm[:ntr]; va=perm[ntr:ntr+nva]
    Xtr=x[tr]; Ytr=try_[tr]; Xva=x[va]; Yva=try_[va]

    best=None
    t0=time.time()
    for rho in [0.80,0.85,0.88,0.90,0.92,0.94,0.95,0.96,0.965,0.97,0.975,0.98,0.985,0.99,0.995]:
        Ztr=ewma(Xtr,rho); Zva=ewma(Xva,rho)
        ts=72+np.arange(96)
        rhopow=rho**(ts+1)
        # features: Z at t (7) + rho^(t+1) (1)
        Ftr=np.concatenate([Ztr[:,ts,:], rhopow[None,:,None]*np.ones((ntr,96,1))],axis=2)
        Fva=np.concatenate([Zva[:,ts,:], rhopow[None,:,None]*np.ones((nva,96,1))],axis=2)
        A=Ftr.reshape(-1,8); b=Ytr.ravel()
        w=np.linalg.lstsq(A,b,rcond=None)[0]
        mae=np.abs(Fva.reshape(-1,8)@w - Yva.ravel()).mean()
        log("rho %.4f val MAE %.4f w=%s"%(rho,mae,np.round(w,4)))
        if best is None or mae<best[0]: best=(mae,rho,w)
    log("BEST rho %.4f MAE %.4f w=%s time %.1fs"%(best[1],best[0],np.round(best[2],4),time.time()-t0))
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
