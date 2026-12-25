# -*- coding: utf-8 -*-
"""Enhanced features with physics-inspired composites."""
import numpy as np

LAGS=[0,1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,64,72,84,96,120,144,167]
DECAYS=[0.6,0.8,0.9,0.95,0.975,0.99,0.995]
WINS=[3,6,12,24,48,72]

def mode_state(x):
    v5=x[:,:,4]; out=np.empty_like(v5); cur=v5[:,0].copy()
    for t in range(v5.shape[1]):
        cur=np.where(v5[:,t]!=0,v5[:,t],cur); out[:,t]=cur
    return out

def build(x,mode=None):
    """return (N,96,F)"""
    N,T,_=x.shape
    if mode is None: mode=mode_state(x)
    # base 6 channels: load,cool,dist,amb,mode,aux
    b=np.concatenate([x[:,:,0:4],mode[:,:,None],x[:,:,5:6]],axis=2).astype(np.float32)
    # physics composites
    load=b[:,:,0]; cool=b[:,:,1]; dist=b[:,:,2]; amb=b[:,:,3]; md=b[:,:,4]; aux=b[:,:,5]
    heat=(load+dist+aux+2.0*md).astype(np.float32)          # net heating drive
    netcool=(heat-2.0*cool).astype(np.float32)
    # extra channels appended
    b2=np.concatenate([b,heat[:,:,None],netcool[:,:,None]],axis=2)  # 8 ch
    C=b2.shape[2]
    # precompute ewma for all steps at once
    ew={}
    for d in DECAYS:
        z=np.empty((N,T,C),dtype=np.float32)
        z[:,0,:]=(1-d)*b2[:,0,:]
        for t in range(1,T): z[:,t,:]=d*z[:,t-1,:]+(1-d)*b2[:,t,:]
        ew[d]=z
    # cumulative sums for window stats
    csum=np.concatenate([np.zeros((N,1,C),dtype=np.float32),np.cumsum(b2,axis=1)],axis=1)
    csum2=np.concatenate([np.zeros((N,1,C),dtype=np.float32),np.cumsum(b2*b2,axis=1)],axis=1)

    feats=[]
    for j in range(96):
        idx=72+j  # effective row (0-based): row73(index72) -> future hour1
        cols=[]
        # current row (all 8)
        cols.append(b2[:,idx,:])
        # lags
        for l in LAGS:
            if l==0: continue
            r=idx-l
            if r<0: cols.append(np.zeros((N,C),dtype=np.float32))
            else: cols.append(b2[:,r,:])
        # ewma at idx
        for d in DECAYS: cols.append(ew[d][:,idx,:])
        # window mean/std
        for w_ in WINS:
            r0=max(0,idx-w_+1); n_=idx-r0+1
            s=(csum[:,idx+1,:]-csum[:,r0,:])/n_
            s2=(csum2[:,idx+1,:]-csum2[:,r0,:])/n_
            var=np.maximum(s2-s*s,0)
            cols.append(s); cols.append(np.sqrt(var))
        # mode stats
        ms=mode[:,:idx+1]
        cols.append(ms.mean(axis=1,keepdims=True))
        cols.append(ms[:,idx:idx+1])
        feats.append(np.concatenate(cols,axis=1))
    return np.stack(feats,axis=1)
