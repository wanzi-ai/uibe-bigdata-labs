# -*- coding: utf-8 -*-
"""FIR linear filter test: T_j = sum_k W_k . x[71+j-k] (shared weights across j)."""
import numpy as np, os, time, traceback
work=os.path.dirname(os.path.abspath(__file__)); pkg=os.path.join(work,"学生包")
LOG=open(os.path.join(work,"_fir_log.txt"),"w",encoding="utf-8")
def log(*a): LOG.write(" ".join(str(x) for x in a)+"\n"); LOG.flush()

def mode_state(x):
    v5=x[:,:,4]; out=np.empty_like(v5); cur=v5[:,0].copy()
    for t in range(v5.shape[1]):
        cur=np.where(v5[:,t]!=0,v5[:,t],cur); out[:,t]=cur
    return out

try:
    trx=np.load(os.path.join(pkg,"train_x.npy")).astype(np.float32)
    try_=np.load(os.path.join(pkg,"train_y.npy")).astype(np.float32)
    N=trx.shape[0]
    ms=mode_state(trx)
    x=np.concatenate([trx[:,:,0:4],ms[:,:,None],trx[:,:,5:6],np.ones((N,168,1),dtype=np.float32)],axis=2)  # +intercept channel
    # build lagged design: for each sample, for each output j, features = x rows [71+j, 70+j, ..., 71+j-D+1]
    D=168  # number of lags
    V=7
    P=D*V
    rng=np.random.default_rng(0); perm=rng.permutation(N)
    ntr=6000; nva=1000
    tr=perm[:ntr]; va=perm[ntr:ntr+nva]

    def accum(ids, ridge):
        XTX=np.zeros((P,P),dtype=np.float64); XTy=np.zeros(P,dtype=np.float64)
        # cache padded x
        xp=np.concatenate([np.zeros((len(ids),D-1,V),dtype=np.float32),x[ids]],axis=1)  # (n, D-1+168, V)
        for j in range(96):
            # rows for sample s: xp[s, (D-1)+71+j - arange(D)] -> indices from (D-1)+71+j down to 71+j
            end=(D-1)+71+j
            idxs=end-np.arange(D)
            F=xp[:,idxs,:].reshape(len(ids),P).astype(np.float64)  # (n,P)
            XTX+=F.T@F; XTy+=F.T@try_[ids,j].astype(np.float64)
        XTX+=ridge*np.eye(P)
        return XTX,XTy

    t0=time.time()
    XTX,XTy=accum(tr,1.0)
    log("XTX built %.1fs"%(time.time()-t0))
    w=np.linalg.solve(XTX,XTy)
    log("weights norm %.3f"%(np.linalg.norm(w)))
    # predict
    def predict(ids):
        xp=np.concatenate([np.zeros((len(ids),D-1,V),dtype=np.float32),x[ids]],axis=1)
        out=np.zeros((len(ids),96),dtype=np.float64)
        ww=w.reshape(D,V)
        for j in range(96):
            end=(D-1)+71+j
            idxs=end-np.arange(D)
            F=xp[:,idxs,:].astype(np.float64)  # (n,D,V)
            out[:,j]=np.einsum('ndv,dv->n',F,ww)
        return out
    ptr=predict(tr); pva=predict(va)
    log("FIR ridge=1 train MAE %.4f val MAE %.4f"%(np.abs(ptr-try_[tr]).mean(),np.abs(pva-try_[va]).mean()))
    # weight profile by lag
    wp=w.reshape(D,V)
    log("weight L2 per lag (first 24): %s"%np.round(np.linalg.norm(wp[:24],axis=1),3))
    log("weight L2 per lag (24-48): %s"%np.round(np.linalg.norm(wp[24:48],axis=1),3))
    log("weight L2 per lag (48-72): %s"%np.round(np.linalg.norm(wp[48:72],axis=1),3))
    log("DONE")
except Exception as e:
    log("ERROR",repr(e));log(traceback.format_exc())
finally: LOG.close()
