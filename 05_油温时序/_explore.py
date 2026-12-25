# -*- coding: utf-8 -*-
import numpy as np, os, sys
work = os.path.dirname(os.path.abspath(__file__))
pkg = os.path.join(work, "学生包")
trx = np.load(os.path.join(pkg,"train_x.npy"))
try_ = np.load(os.path.join(pkg,"train_y.npy"))
tex = np.load(os.path.join(pkg,"test_x.npy"))
L=[]; A=L.append
A("train_x %s %s  train_y %s %s  test_x %s %s"%(trx.shape,trx.dtype,try_.shape,try_.dtype,tex.shape,tex.dtype))
A("finite x: %s y: %s"%(np.isfinite(trx).all(), np.isfinite(try_).all()))
A("")
A("=== train_y stats ===")
A("min %.4f max %.4f mean %.4f std %.4f"%(try_.min(),try_.max(),try_.mean(),try_.std()))
A("y[0][:12] = %s"%np.array2string(try_[0,:12],precision=4))
A("y[1][:12] = %s"%np.array2string(try_[1,:12],precision=4))
A("y per-step mean first/last: %.4f %.4f"%(try_[:,0].mean(),try_[:,-1].mean()))
A("y per-step std first/last: %.4f %.4f"%(try_[:,0].std(),try_[:,-1].std()))
A("")
A("=== train_x per-variable stats (over all samples & steps) ===")
names=["v1 load","v2 cool","v3 disturb","v4 ambient","v5 mode","v6 aux"]
for k in range(6):
    v=trx[:,:,k]
    A("%-12s min %8.3f max %8.3f mean %8.3f std %8.3f  uniq~%d"%(
        names[k],v.min(),v.max(),v.mean(),v.std(),len(np.unique(np.round(v.ravel(),4)))))
A("")
A("=== v5 mode values ===")
A("unique rounded v5: %s"%np.array2string(np.unique(np.round(trx[:,:,5],3))[:30],precision=3))
A("v5 first row values: %s"%np.array2string(np.unique(trx[:,0,4]),precision=3))
A("v5[:,0] counts: %s"%str(dict(zip(*np.unique(trx[:,0,4],return_counts=True)))))
A("")
A("=== sample train_x[0] first 5 rows ===")
A(np.array2string(trx[0,:5,:],precision=4))
A("=== sample train_x[0] rows 70-78 ===")
A(np.array2string(trx[0,70:79,:],precision=4))
A("")
A("=== test_x stats ===")
for k in range(6):
    v=tex[:,:,k]
    A("%-12s min %8.3f max %8.3f mean %8.3f std %8.3f"%(names[k],v.min(),v.max(),v.mean(),v.std()))
A("")
A("=== train/test distribution shift (per var mean/std) ===")
for k in range(6):
    A("%-12s train mu %.4f sd %.4f | test mu %.4f sd %.4f"%(
        names[k],trx[:,:,k].mean(),trx[:,:,k].std(),tex[:,:,k].mean(),tex[:,:,k].std()))
A("")
A("=== correlation of y[:,0] with input columns at step 72 (effective hour1) ===")
# row index 72 = future hour1; features at that row
for k in range(6):
    c=np.corrcoef(trx[:,72,k],try_[:,0])[0,1]
    A("v%d corr with y_step1: %.4f"%(k+1,c))
A("=== correlation of y[:,0] with input columns averaged over rows ===")
for k in range(6):
    c=np.corrcoef(trx[:,:,k].mean(axis=1),try_[:,0])[0,1]
    A("v%d(mean) corr with y_step1: %.4f"%(k+1,c))
A("")
A("=== y autocorrelation across steps (mean over samples) ===")
A("corr(y_t,y_t+1) avg %.4f"%np.mean([np.corrcoef(try_[:,t],try_[:,t+1])[0,1] for t in range(95)]))
A("corr(y_t,y_t+24) avg %.4f"%np.mean([np.corrcoef(try_[:,t],try_[:,t+24])[0,1] for t in range(72)]))
with open(os.path.join(work,"_explore_out.txt"),"w",encoding="utf-8") as f:
    f.write("\n".join(L))
print("done")
