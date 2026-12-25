# -*- coding: utf-8 -*-
"""Try to reverse-engineer the thermal recursion: T_t = rho*T_{t-1} + (1-rho)*target_t"""
import numpy as np, os, time, traceback
work = os.path.dirname(os.path.abspath(__file__))
pkg = os.path.join(work,"学生包")
LOG = open(os.path.join(work,"_physics_log.txt"),"w",encoding="utf-8")
def log(*a):
    LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()

def mode_state(x):
    v5=x[:,:,4]; out=np.zeros(v5.shape,dtype=np.float32)
    cur=v5[:,0].copy()
    for t in range(v5.shape[1]):
        cur=np.where(v5[:,t]!=0,v5[:,t],cur)
        out[:,t]=cur
    return out

def ewma(x,rho):
    """x:(N,T,K) -> (N,T,K) exponential weighted mean with decay rho"""
    N,T,K=x.shape
    out=np.empty_like(x,dtype=np.float64)
    out[:,0,:]=(1-rho)*x[:,0,:]
    for t in range(1,T):
        out[:,t,:]=rho*out[:,t-1,:]+(1-rho)*x[:,t,:]
    return out

try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float64)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float64)
    N=trx.shape[0]
    # alignment check
    log("=== alignment check: corr y[:,0] with x[:,row,k] ===")
    for row in [70,71,72,73]:
        cs=[np.corrcoef(trx[:,row,k],try_[:,0])[0,1] for k in [0,1,2,3,5]]
        log("row %d: %s"%(row,np.round(cs,4)))
    # build design matrix with intercept
    ms=mode_state(trx)
    x=np.concatenate([trx[:,:,0:4], ms[:,:,None], trx[:,:,5:6]],axis=2)  # (N,168,6)
    x=np.concatenate([np.ones((N,168,1)),x],axis=2)  # + intercept -> (N,168,7)

    nr=11000; nv=N-nr
    Xtr=x[:nr]; Ytr=try_[:nr]; Xva=x[nr:]; Yva=try_[nr:]

    best=None
    for rho in [0.5,0.6,0.7,0.75,0.8,0.85,0.88,0.9,0.92,0.94,0.95,0.96,0.97,0.98,0.985,0.99,0.995,0.998]:
        Z=ewma(Xtr,rho)
        # alignment A: y[j] -> Z row 72+j
        for off,name in [(72,"A72"),(71,"A71")]:
            Zs=Z[:,off:off+96,:]
            b=np.linalg.lstsq(Zs.reshape(-1,7),Ytr.ravel(),rcond=None)[0]
            pred=(Zs@b).reshape(nr,96)
            mae=np.abs(pred-Ytr).mean()
            log("rho %.4f %s MAE %.4f b=%s"%(rho,name,mae,np.round(b,3)))
            if best is None or mae<best[0]:
                best=(mae,rho,off,b,name)
    log("BEST train: MAE %.4f rho %.4f off %d name %s b=%s"%(best[0],best[1],best[2],best[4],np.round(best[3],4)))
    # validate
    rho,off,b=best[1],best[2],best[3]
    Zva=ewma(Xva,rho)
    pred=(Zva[:,off:off+96,:]@b).reshape(nv,96)
    log("VAL MAE %.4f"%np.abs(pred-Yva).mean())
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally:
    LOG.close()
