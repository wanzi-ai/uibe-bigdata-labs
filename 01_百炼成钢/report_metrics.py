# -*- coding: utf-8 -*-
"""报告数据源：按模板要求的 WMAPE 指标，重算 V1-V6 及最终时长方案
WMAPE = sum(|y - yhat|) / sum(|y|)
与 build_final.py 使用完全相同的特征定义与切分，确保报告数字与实验一致。
"""
import pandas as pd, numpy as np, warnings, json
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
SEED=42
BASE=r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\百炼成钢\student_package\student_package"
ROOT=r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\百炼成钢"
load=lambda n: pd.read_csv(BASE+"\\"+n,encoding="utf-8-sig")
train=load("samples_train.csv"); proc=load("process_hourly.csv"); ev=load("event_records.csv"); hist=load("history.csv")
for d,c in [(train,"reference_time"),(proc,"timestamp"),(ev,"event_time"),(hist,"reference_time"),(hist,"end_time")]:
    d[c]=pd.to_datetime(d[c])
pcols=[c for c in proc.columns if c.startswith("process_")]; ecols=[c for c in ev.columns if c.startswith("event_f")]
def cw(times,vals,refs,hours):
    times=np.asarray(times,np.datetime64);o=np.argsort(times);ts=times[o];vs=np.asarray(vals,float)[o]
    cs=np.concatenate([[0.0],np.cumsum(vs)]);refs=np.asarray(refs,np.datetime64)
    hi=np.searchsorted(ts,refs,side="right");lo=np.searchsorted(ts,refs-np.timedelta64(int(hours*3600),"s"),side="right")
    cnt=hi-lo;s=cs[hi]-cs[lo]
    return np.where(cnt>0,s/np.maximum(cnt,1),np.nan)
def build(s,H,version):
    X=pd.DataFrame(index=np.arange(len(s)))
    refs=s.reference_time.values; rt=s.reference_time
    if version>=2: X["line_L2"]=(s.line_id.values=="L2").astype(float)
    if version>=3:
        X["hour_sin"]=np.sin(2*np.pi*rt.dt.hour.values/24);X["hour_cos"]=np.cos(2*np.pi*rt.dt.hour.values/24)
        X["dow"]=rt.dt.dayofweek.values.astype(float)
    if version>=4:
        T=proc.timestamp.values
        for c in pcols:
            for W in [3,12,24]: X["{}_m{}".format(c,W)]=cw(T,proc[c].values,refs,W)
    if version>=5:
        T2=ev.event_time.values
        for c in ecols:
            for W in [24,72]: X["{}_m{}".format(c,W)]=cw(T2,ev[c].values,refs,W)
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
def wmape(y,p): return float(np.sum(np.abs(y-p))/np.sum(np.abs(y)))
def ridge(a=5.0): return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=a))
def gbm(): return lgb.LGBMRegressor(n_estimators=250,learning_rate=0.03,num_leaves=7,min_child_samples=60,
    colsample_bytree=0.85,reg_lambda=10,random_state=SEED,verbose=-1,n_jobs=4)
ts=train.sort_values("reference_time").reset_index(drop=True);cut=int(len(ts)*.8)
tr=ts.iloc[:cut].reset_index(drop=True);va=ts.iloc[cut:].reset_index(drop=True)
Htr=hist[hist.end_time<=tr.reference_time.max()]
vers=[("V1","近期历史均值（基线）",1,"ridge"),
      ("V2","+ 通道与周期特征",3,"ridge"),
      ("V3","+ 小时级过程特征",4,"ridge"),
      ("V4","+ 事件特征（全特征）",5,"ridge"),
      ("V5","LightGBM 全特征",5,"lgb"),
      ("V6","收缩岭回归（最终时长）",1,"ridge20")]
R={}
for tag,desc,ver,kind in vers:
    Xtr=build(tr,Htr,ver);Xva=build(va,hist,ver)
    for tgt in ["target_output","target_duration"]:
        m=gbm() if kind=="lgb" else (ridge(20.0) if kind=="ridge20" else ridge())
        m.fit(Xtr.values,tr[tgt].values);p=m.predict(Xva.values)
        R[tag+"|"+tgt]=dict(WMAPE=round(wmape(va[tgt].values,p),4),
                            MAE=round(mean_absolute_error(va[tgt].values,p),3))
# 最终提交方案：产出 V5(LGBM)，时长 V6(收缩岭回归)
R["FINAL|target_output"]=R["V5|target_output"]
R["FINAL|target_duration"]=R["V6|target_duration"]
json.dump(R,open(ROOT+r"\report_metrics.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
lines=["版本 | 方法 | 产出WMAPE | 产出MAE | 时长WMAPE | 时长MAE"]
for tag,desc,ver,kind in vers:
    a=R[tag+"|target_output"];b=R[tag+"|target_duration"]
    lines.append("{} | {} | {:.4f} | {:.2f} | {:.4f} | {:.2f}".format(tag,desc,a["WMAPE"],a["MAE"],b["WMAPE"],b["MAE"]))
lines.append("FINAL | 产出V5 + 时长V6 | {:.4f} | {:.2f} | {:.4f} | {:.2f}".format(
    R["FINAL|target_output"]["WMAPE"],R["FINAL|target_output"]["MAE"],
    R["FINAL|target_duration"]["WMAPE"],R["FINAL|target_duration"]["MAE"]))
open(ROOT+r"\report_metrics_out.txt","w",encoding="utf-8").write("\n".join(lines))
print("done")
