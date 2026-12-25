# -*- coding: utf-8 -*-
"""Feature builder for transformer oil-temp time-series."""
import numpy as np

LAGS = [0,1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,56,64,72,84,96,120,144,167]
DECAYS = [0.80,0.90,0.95,0.975,0.99,0.995,0.999]
WINS = [3,6,12,24,48,72]
USE_VARS = [0,1,2,3,5]  # v1,v2,v3,v4,v6 (exclude v5 mode handled separately)

def mode_state(x):
    """x: (N,168,6). v5 at col4 is command; first col gives initial mode."""
    v5 = x[:,:,4]
    out = np.zeros(v5.shape, dtype=np.float32)
    cur = v5[:,0].copy()
    for t in range(v5.shape[1]):
        cmd = v5[:,t]
        cur = np.where(cmd!=0, cmd, cur)
        out[:,t] = cur
    return out

def build_features(x, mode=None):
    """Return features for all 96 output steps: shape (N,96,F)."""
    N = x.shape[0]
    T = x.shape[1]  # 168
    if mode is None:
        mode = mode_state(x)
    xv = x[:,:,USE_VARS].astype(np.float32)   # (N,168,5)

    feats = []
    # --- lag features relative to effective row idx = 71+j ---
    # We build for each j: lags into rows <= 71+j
    for j in range(96):
        idx = 71 + j
        cols = []
        # current row 6 vars (v5 replaced by mode state)
        cur = np.concatenate([x[:,idx,0:4], mode[:,idx:idx+1], x[:,idx,5:6]], axis=1)
        cols.append(cur)
        # lagged rows
        for l in LAGS:
            if l==0: continue
            r = idx - l
            if r < 0:
                cols.append(np.zeros((N,6),dtype=np.float32))
            else:
                cols.append(np.concatenate([x[:,r,0:4], mode[:,r:r+1], x[:,r,5:6]],axis=1))
        # decay-weighted cumulative of vars over rows 0..idx
        for d in DECAYS:
            w = np.zeros((T,),dtype=np.float32)
            # weight for row r = d^(idx-r), r<=idx
            rr = np.arange(idx+1)
            w[rr] = d**(idx-rr)
            acc = np.tensordot(w, xv, axes=(0,1))  # (N,5)
            cols.append(acc)
        # window means
        for w_ in WINS:
            r0 = max(0, idx-w_+1)
            seg = xv[:,r0:idx+1,:]
            cols.append(seg.mean(axis=1))
            cols.append(seg.std(axis=1))
        # mode cumulative stats
        ms = mode[:,:idx+1]
        cols.append(ms.mean(axis=1,keepdims=True))
        cols.append(ms[:,idx:idx+1])
        feats.append(np.concatenate(cols,axis=1))
    return np.stack(feats,axis=1)  # (N,96,F)
