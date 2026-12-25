# -*- coding: utf-8 -*-
"""Fit physical thermal ODE: dT = A*load + B*mode*load + C*dist + D*aux + (E+F*cool)*(amb-T)"""
import numpy as np, os, time, traceback
from scipy.optimize import minimize
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_physfit_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()

def mode_state(x):
    v5=x[:,:,4]; out=np.empty_like(v5); cur=v5[:,0].copy()
    for t in range(v5.shape[1]):
        cur=np.where(v5[:,t]!=0,v5[:,t],cur); out[:,t]=cur
    return out

def simulate(p,x,ms,variant):
    A,B,C,D,E,F,T0=p[:7]
    N,T,_=x.shape
    load=x[:,:,0]; cool=x[:,:,1]; dist=x[:,:,2]; amb=x[:,:,3]; aux=x[:,:,5]
    Tcur=np.full(N,T0,dtype=np.float64)
    preds=np.empty((N,96),dtype=np.float64)
    o=0
    for t in range(T):
        eff=load[:,t]+dist[:,t]
        if variant==1:
            dT=A*load[:,t]+B*ms[:,t]+C*dist[:,t]+D*aux[:,t]+(E+F*cool[:,t])*(amb[:,t]-Tcur)
        elif variant==2:
            dT=A*eff+B*ms[:,t]*eff+C*dist[:,t]+D*aux[:,t]+(E+F*cool[:,t])*(amb[:,t]-Tcur)
        elif variant==3:
            dT=A*eff+B*ms[:,t]*load[:,t]+C*dist[:,t]+D*aux[:,t]+(E+F*cool[:,t])*(amb[:,t]-Tcur)
        Tcur=Tcur+dT
        if t>=72:
            preds[:,o]=Tcur; o+=1
    return preds

try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float64)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float64)
    N=trx.shape[0]
    ms=mode_state(trx)
    rng=np.random.default_rng(0)
    perm=rng.permutation(N)
    ntr=5000; nva=2000
    tr=perm[:ntr]; va=perm[ntr:ntr+nva]
    xtr=trx[tr]; ytr=try_[tr]; mstr=ms[tr]
    xva=trx[va]; yva=try_[va]; msva=ms[va]

    for variant in [1,2,3]:
        t0=time.time()
        def loss(p):
            pr=simulate(p,xtr,mstr,variant)
            return np.mean((pr-ytr)**2)
        best=None
        for init in [[1,1,0.5,1,0.05,0.01,36],[2,2,1,2,0.1,0.02,36],[0.5,3,0.5,1,0.02,0.005,36]]:
            r=minimize(loss,init,method="Nelder-Mead",options={"maxiter":4000,"xatol":1e-6,"fatol":1e-8})
            if best is None or r.fun<best.fun: best=r
        p=best.x
        prtr=simulate(p,xtr,mstr,variant); prva=simulate(p,xva,msva,variant)
        log("variant %d params=%s"%(variant,np.round(p,5)))
        log("  train MAE %.4f val MAE %.4f time %.1fs"%(np.abs(prtr-ytr).mean(),np.abs(prva-yva).mean(),time.time()-t0))
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
