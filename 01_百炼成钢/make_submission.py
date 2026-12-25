# -*- coding: utf-8 -*-
"""生成最终提交：产出用 V6 LightGBM，时长用 alpha=20 的收缩岭回归（过程+近期基线）"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
SEED=42
BASE=r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\百炼成钢\student_package\student_package"
ROOT=r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\百炼成钢"
load=lambda n: pd.read_csv(BASE+"\\"+n,encoding="utf-8-sig")
train=load("samples_train.csv"); test=load("samples_test.csv")
proc=load("process_hourly.csv"); ev=load("event_records.csv"); hist=load("history.csv")
for d,c in [(train,"reference_time"),(test,"reference_time"),(proc,"timestamp"),(ev,"event_time"),(hist,"reference_time"),(hist,"end_time")]:
    d[c]=pd.to_datetime(d[c])
pcols=[c for c in proc.columns if c.startswith("process_")]; ecols=[c for c in ev.columns if c.startswith("event_f")]
def cw(times,vals,refs,hours):
    times=np.asarray(times,np.datetime64);o=np.argsort(times);ts=times[o];vs=np.asarray(vals,float)[o]
    cs=np.concatenate([[0.0],np.cumsum(vs)]);refs=np.asarray(refs,np.datetime64)
    hi=np.searchsorted(ts,refs,side="right");lo=np.searchsorted(ts,refs-np.timedelta64(int(hours*3600),"s"),side="right")
    cnt=hi-lo;s=cs[hi]-cs[lo]
    return np.where(cnt>0,s/np.maximum(cnt,1),np.nan)
def build(s,H,kind):
    refs=s.reference_time.values; rt=s.reference_time
    X=pd.DataFrame(index=np.arange(len(s)))
    if kind=="lgb_out":
        X["line_L2"]=(s.line_id.values=="L2").astype(float)
        X["hour_sin"]=np.sin(2*np.pi*rt.dt.hour.values/24);X["hour_cos"]=np.cos(2*np.pi*rt.dt.hour.values/24)
        X["dow"]=rt.dt.dayofweek.values.astype(float)
        T=proc.timestamp.values
        for c in pcols:
            for W in [3,12,24]: X["{}_m{}".format(c,W)]=cw(T,proc[c].values,refs,W)
        T2=ev.event_time.values
        for c in ecols:
            for W in [24,72]: X["{}_m{}".format(c,W)]=cw(T2,ev[c].values,refs,W)
    else:  # duration
        T=proc.timestamp.values
        for c in pcols: X["{}_m6".format(c)]=cw(T,proc[c].values,refs,6)
    H=H.sort_values("end_time")
    en=np.asarray(H.end_time.values,np.datetime64);oo=H.target_output.values.astype(float);dd=H.target_duration.values.astype(float)
    hi=np.searchsorted(en,np.asarray(refs,np.datetime64),side="right")
    for K in [5,10,20]:
        o=np.full(len(refs),np.nan);d=np.full(len(refs),np.nan)
        for i,h in enumerate(hi):
            if h>0:
                lo=max(0,h-K);o[i]=oo[lo:h].mean();d[i]=dd[lo:h].mean()
        X["recent{}_out".format(K)]=o;X["recent{}_dur".format(K)]=d
    X["h_cnt"]=hi.astype(float)
    return X
# 产出 V6
mo=lgb.LGBMRegressor(n_estimators=250,learning_rate=0.03,num_leaves=7,min_child_samples=60,
    colsample_bytree=0.85,reg_lambda=10,random_state=SEED,verbose=-1,n_jobs=4)
mo.fit(build(train,hist,"lgb_out").values,train.target_output.values)
po=mo.predict(build(test,hist,"lgb_out").values)
# 时长 alpha=20
md=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=20.0))
md.fit(build(train,hist,"dur").values,train.target_duration.values)
pd_=md.predict(build(test,hist,"dur").values)
sub=pd.DataFrame({"sample_id":test.sample_id.values,"pred_output":np.round(po,2),"pred_duration":np.round(pd_,2)})
sub.to_csv(ROOT+r"\result_百炼成钢.csv",index=False,encoding="utf-8-sig")
print("rows={} out mean={:.2f} std={:.2f}; dur mean={:.2f} std={:.2f}".format(
    len(sub),sub.pred_output.mean(),sub.pred_output.std(),sub.pred_duration.mean(),sub.pred_duration.std()))
print(sub.head(5).to_string(index=False))
