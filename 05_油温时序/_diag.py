# -*- coding: utf-8 -*-
import numpy as np, os, traceback
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_diag_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()
try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float64)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float64)
    N=trx.shape[0]
    # noise estimate: second difference of y across steps
    d2=try_[:,2:]-2*try_[:,1:-1]+try_[:,:-2]
    log("y 2nd-diff std %.4f -> noise sigma approx %.4f"%(d2.std(),d2.std()/np.sqrt(6)))
    # smooth y with 5-point moving avg and check residual
    k=np.ones(5)/5
    sm=np.apply_along_axis(lambda v: np.convolve(v,k,mode='same'),1,try_)
    res=try_-sm
    log("y - smooth5 std %.4f mean|res| %.4f"%(res.std(),np.abs(res).mean()))
    # how much of y is explained by per-sample mean + linear trend
    t=np.arange(96)
    base=try_.mean(axis=1,keepdims=True)
    log("y std %.4f, within-sample std %.4f"%(try_.std(),(try_-base).std()))
    # correlation of y level with input cumulative sums
    def mode_state(x):
        v5=x[:,:,4]; out=np.zeros(v5.shape,dtype=np.float32); cur=v5[:,0].copy()
        for tt in range(v5.shape[1]):
            cur=np.where(v5[:,tt]!=0,v5[:,tt],cur); out[:,tt]=cur
        return out
    ms=mode_state(trx)
    x=np.concatenate([trx[:,:,0:4],ms[:,:,None],trx[:,:,5:6]],axis=2)
    # cumulative sums over effective rows 0..71 (past) and full 0..167
    for rng,name in [((0,72),"past72"),((0,168),"full168"),((72,168),"future96")]:
        s=x[:,rng[0]:rng[1],:].mean(axis=1)
        cs=[np.corrcoef(s[:,k],try_[:,0])[0,1] for k in range(6)]
        log("%s mean corr with y0: %s"%(name,np.round(cs,3)))
    # check y level vs x effective row correlation at each step j
    log("=== corr(y[:,j], x[:,72+j,0]) for j in 0..95 ===")
    cs=[np.corrcoef(trx[:,72+j,0],try_[:,j])[0,1] for j in range(96)]
    log("min %.3f max %.3f mean %.3f"%(min(cs),max(cs),np.mean(cs)))
    # nonlinearity: does cooling interact with load? Fit linear model with interactions
    from sklearn.linear_model import Ridge
    # use ewma features at rho=0.95
    def ewma(x,rho):
        out=np.empty_like(x,dtype=np.float64); out[:,0,:]=(1-rho)*x[:,0,:]
        for tt in range(1,x.shape[1]): out[:,tt,:]=rho*out[:,tt-1,:]+(1-rho)*x[:,tt,:]
        return out
    rho=0.95
    Z=ewma(x,rho)  # (N,168,6)
    idx=72
    base_s=Z[:,idx:idx+96,:]
    feats=[base_s]
    # interactions
    feats.append((base_s[:,:,0:1]*base_s[:,:,1:2]))  # load*cool
    feats.append((base_s[:,:,0:1]*base_s[:,:,4:5]))  # load*mode
    feats.append((base_s[:,:,5:6]*base_s[:,:,1:2]))  # aux*cool
    feats.append((base_s[:,:,0:1]**2))
    feats.append((base_s[:,:,1:2]**2))
    F=np.concatenate(feats,axis=2)
    ns=11000
    Xtr=F[:ns].reshape(ns,-1); Ytr=try_[:ns].ravel()
    Xva=F[ns:].reshape(N-ns,-1); Yva=try_[ns:].ravel()
    for a in [0.1,1,10,100]:
        m=Ridge(alpha=a).fit(Xtr,Ytr)
        p=m.predict(Xva)
        log("ridge a=%g MAE %.4f"%(a,np.abs(p-Yva).mean()))
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
