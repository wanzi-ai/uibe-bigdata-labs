import os, collections, csv
from PIL import Image
base=r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116\student_package"
lines=[]
with open(os.path.join(base,"train.csv"),encoding="utf-8-sig") as f:
    tr=list(csv.DictReader(f))
with open(os.path.join(base,"sample_submission.csv"),encoding="utf-8-sig") as f:
    te=list(csv.DictReader(f))
lines.append("train rows %d test rows %d"%(len(tr),len(te)))
lines.append("train label dist "+str(dict(sorted(collections.Counter(r["label"] for r in tr).items()))))
lines.append("sample label dist "+str(dict(sorted(collections.Counter(r["label"] for r in te).items()))))
for d in ["train","test"]:
    fs=os.listdir(os.path.join(base,d))
    lines.append(d+" files %d"%len(fs)+" sample "+str(fs[:3]))
    im=Image.open(os.path.join(base,d,fs[0]))
    lines.append(d+" image "+str(im.size)+" "+im.mode)
lines.append("train dup ids %d"%(len(tr)-len(set(r["image_id"] for r in tr))))
lines.append("sample ids == test files? "+str(set(r["image_id"] for r in te)==set(os.path.splitext(x)[0] for x in os.listdir(os.path.join(base,"test")))))
lines.append("train ids == train files? "+str(set(r["image_id"] for r in tr)==set(os.path.splitext(x)[0] for x in os.listdir(os.path.join(base,"train")))))
open(r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116\_data_info.txt","w",encoding="utf-8").write("\n".join(lines))
