# -*- coding: utf-8 -*-
"""百炼成钢最终版：统一特征/切分下的六版本对比 + 测试集提交生成
严格信息边界：仅使用 reference_time 及之前的 process/event/history 数据。
"""
import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb

SEED=42
BASE=r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\百炼成钢\student_package\student_package"
ROOT=r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\百炼成钢"
load=lambda n: pd.read_csv(BASE+"\\"+n,encoding="utf-8-sig")
train=load("samples_train.csv"); test=load("samples_test.csv")
proc=load("process_hourly.csv"); ev=load("event_records.csv"); hist=load("history.csv")
for d,c in [(train,"reference_time"),(test,"reference_time"),(proc,"timestamp"),(ev,"event_time"),(hist,"reference_time"),(hist,"end_time")]:
    d[c]=pd.to_datetime(d[c])
pcols=[c for c in proc.columns if c.startswith("process_")]
ecols=[c for c in ev.columns if c.startswith("event_f")]

# ---- 向量化时间窗均值（仅 ref 之前）----
def cw(times,vals,refs,hours):
    times=np.asarray(times,np.datetime64); o=np.argsort(times); ts=times[o]; vs=np.asarray(vals,float)[o]
    cs=np.concatenate([[0.0],np.cumsum(vs)]); refs=np.asarray(refs,np.datetime64)
    hi=np.searchsorted(ts,refs,side="right"); lo=np.searchsorted(ts,refs-np.timedelta64(int(hours*3600),"s"),side="right")
    cnt=hi-lo; s=cs[hi]-cs[lo]
    return np.where(cnt>0,s/np.maximum(cnt,1),np.nan)

def build(samples, H, version):
    """version: 1..5 逐级加特征；字段集合对应六个实验版本"""
    X=pd.DataFrame(index=np.arange(len(samples)))
    refs=samples.reference_time.values; rt=samples.reference_time
    if version>=2:
        X["line_L2"]=(samples.line_id.values=="L2").astype(float)
    if version>=3:
        X["hour_sin"]=np.sin(2*np.pi*rt.dt.hour.values/24)
        X["hour_cos"]=np.cos(2*np.pi*rt.dt.hour.values/24)
        X["dow"]=rt.dt.dayofweek.values.astype(float)
    if version>=4:
        T=proc.timestamp.values
        for c in pcols:
            for W in [3,12,24]: X["{}_m{}".format(c,W)]=cw(T,proc[c].values,refs,W)
    if version>=5:
        T2=ev.event_time.values
        for c in ecols:
            for W in [24,72]: X["{}_m{}".format(c,W)]=cw(T2,ev[c].values,refs,W)
    # 历史近期水平：所有版本都可用（只含已完成批次）
    H=H.sort_values("end_time")
    en=np.asarray(H.end_time.values,np.datetime64)
    oo=H.target_output.values.astype(float); dd=H.target_duration.values.astype(float)
    hi=np.searchsorted(en,np.asarray(refs,np.datetime64),side="right")
    for K in [5,10,20]:
        o=np.full(len(refs),np.nan); d=np.full(len(refs),np.nan)
        for i,h in enumerate(hi):
            if h>0:
                lo=max(0,h-K); o[i]=oo[lo:h].mean(); d[i]=dd[lo:h].mean()
        X["recent{}_out".format(K)]=o; X["recent{}_dur".format(K)]=d
    X["h_cnt"]=hi.astype(float)
    return X

def get_model(kind):
    if kind=="ridge":
        return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=5.0))
    return lgb.LGBMRegressor(n_estimators=250,learning_rate=0.03,num_leaves=7,min_child_samples=60,
        colsample_bytree=0.85,reg_lambda=10,random_state=SEED,verbose=-1,n_jobs=4)

def met(y,p): return (mean_absolute_error(y,p),np.sqrt(mean_squared_error(y,p)))

# ---------- 时间顺序验证 ----------
ts=train.sort_values("reference_time").reset_index(drop=True)
n=len(ts); cut=int(n*0.8)
tr=ts.iloc[:cut].reset_index(drop=True); va=ts.iloc[cut:].reset_index(drop=True)
Htr=hist[hist.end_time<=tr.reference_time.max()].copy()
versions=[
 ("V1","近期历史均值（基线）",1,"ridge"),
 ("V2","+ 通道标识",2,"ridge"),   # 占位：v2与v1同特征，改模型
 ("V3","+ 时间周期特征",3,"ridge"),
 ("V4","+ 小时级过程特征",4,"ridge"),
 ("V5","+ 事件特征（全特征岭回归）",5,"ridge"),
 ("V6","LightGBM 非线性融合（最终）",5,"lgb"),
]
res={}
out=[]
def w(s=""): out.append(str(s))
w("验证集：{} 行，时间 {} ~ {}".format(len(va),va.reference_time.min(),va.reference_time.max()))
w("切分：前80%训练 / 后20%验证（模拟未见未来月份）")
w("")
w("{:<4} {:<28} {:>10} {:>10} {:>10} {:>10}".format("版本","方法","产出MAE","产出RMSE","时长MAE","时长RMSE"))
for tag,desc,ver,kind in versions:
    Xtr=build(tr,Htr,ver); Xva=build(va,hist,ver)
    row=[]
    for tgt in ["target_output","target_duration"]:
        km=get_model(kind); km.fit(Xtr.values,tr[tgt].values); p=km.predict(Xva.values)
        a,rm=met(va[tgt].values,p); res[tag+"|"+tgt]=dict(MAE=round(a,3),RMSE=round(rm,3))
        row += [a,rm]
    w("{:<4} {:<28} {:>10.3f} {:>10.3f} {:>10.3f} {:>10.3f}".format(tag,desc,*row))
w("")

# ---------- 用全量训练重训并预测测试集 ----------
w("最终提交方案：产出=V6(LightGBM)，时长=V1(近期历史均值+岭回归)")
Xall_o=build(train,hist,5); Xtest_o=build(test,hist,5)
mo=get_model("lgb"); mo.fit(Xall_o.values,train.target_output.values)
pred_o=mo.predict(Xtest_o.values)
Xall_d=build(train,hist,1); Xtest_d=build(test,hist,1)
md=get_model("ridge"); md.fit(Xall_d.values,train.target_duration.values)
pred_d=md.predict(Xtest_d.values)
sub=pd.DataFrame({"sample_id":test.sample_id.values,
                  "pred_output":np.round(pred_o,2),
                  "pred_duration":np.round(pred_d,2)})
sub.to_csv(ROOT+r"\result_百炼成钢.csv",index=False,encoding="utf-8-sig")
w("提交文件 result_百炼成钢.csv：{} 行".format(len(sub)))
w(sub.head(3).to_string(index=False))
w("pred_output mean/std: {:.2f}/{:.2f}; pred_duration mean/std: {:.2f}/{:.2f}".format(
    sub.pred_output.mean(),sub.pred_output.std(),sub.pred_duration.mean(),sub.pred_duration.std()))

json.dump(res,open(ROOT+r"\version_results.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
open(ROOT+r"\build_final_out.txt","w",encoding="utf-8").write("\n".join(out))
print("done")
