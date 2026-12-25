# -*- coding: utf-8 -*-
"""ONNX pretrained features -> classifier -> prior-constrained allocation."""
import os, sys, csv, json, argparse
sys.path.insert(0, r"C:\Users\dell\.workbuddy\binaries\python\envs\ort310")
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score

BASE = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116\student_package"
OUT = r"C:\Users\dell\Desktop\UIBE course\大数据与人工智能\长尾疑云1116"
MODEL = os.path.join(OUT, "_models", "testcurl.onnx")
MEAN = np.array([103.94, 116.78, 123.68], dtype=np.float32)
SCALE = np.float32(0.017)

def load_ids():
    with open(os.path.join(BASE, "train.csv"), encoding="utf-8-sig") as f:
        tr = [(r["image_id"], int(r["label"])) for r in csv.DictReader(f)]
    with open(os.path.join(BASE, "sample_submission.csv"), encoding="utf-8-sig") as f:
        te = [r["image_id"] for r in csv.DictReader(f)]
    return tr, te

def read_images(split, ids):
    folder = os.path.join(BASE, split)
    return np.stack([np.asarray(Image.open(os.path.join(folder, i + ".png")).convert("RGB"), dtype=np.float32) for i in ids])

def preprocess(imgs):
    # imgs float HWC in 0..255; resize to 224, normalize, produce NCHW
    resized = np.stack([np.asarray(Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).resize((224, 224), Image.BICUBIC), dtype=np.float32) for im in imgs])
    x = (resized - MEAN) * SCALE
    return x.transpose(0, 3, 1, 2).astype(np.float32)

def extract_features(imgs, batch=64):
    import onnxruntime as ort
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    outs = sess.get_outputs()
    out_names = [o.name for o in outs]
    feat_name = None
    for o in outs:
        if o.name not in ("output", "mobilenetv20_output_pred_fwd") and "pred" not in o.name.lower():
            shp = o.shape
            if isinstance(shp, list) and len(shp) == 2 and isinstance(shp[1], int) and shp[1] > 500:
                feat_name = o.name
    target = feat_name or out_names[0]
    fixed = sess.get_inputs()[0].shape[0]
    bsz = 1 if isinstance(fixed, int) and fixed > 0 else batch
    feats = []
    for i in range(0, len(imgs), bsz):
        x = preprocess(imgs[i:i+bsz])
        res = sess.run([target], {inp: x})[0]
        feats.append(res.reshape(len(x), -1))
    return np.concatenate(feats, axis=0), out_names, target

def augment(imgs):
    out = [imgs]
    out.append(imgs[:, :, ::-1, :])
    out.append(np.roll(imgs, 2, axis=1))
    out.append(np.roll(imgs, -2, axis=1))
    return np.concatenate(out, axis=0)

def allocate_by_prior(proba, counts):
    n, k = proba.shape
    slots = np.repeat(np.arange(k), counts)
    cost = -np.log(np.clip(proba, 1e-9, 1))
    r, c = linear_sum_assignment(cost[:, slots])
    out = np.empty(n, dtype=int)
    out[r] = slots[c]
    return out

def make_model(name, seed=0):
    parts = name.split("_")
    nw = "nw" in parts
    cw = None if nw else "balanced"
    if parts[0] == "lr":
        C = float(parts[1])
        return LogisticRegression(C=C, max_iter=3000, class_weight=cw, random_state=seed)
    if parts[0] == "svc":
        C = float(parts[1])
        return SVC(C=C, gamma="scale", kernel="rbf", probability=True, class_weight=cw, random_state=seed)
    if name.startswith("lda"):
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    raise ValueError(name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["features", "cv", "submit", "all"])
    args = ap.parse_args()
    tr, te = load_ids()
    y = np.array([t[1] for t in tr])
    tr_ids = [t[0] for t in tr]
    Xf = os.path.join(OUT, "_deep_feats.npz")
    if args.stage in ("features", "all"):
        imgs_tr = read_images("train", tr_ids)
        imgs_te = read_images("test", te)
        ftr, names, target = extract_features(imgs_tr)
        fte, _, _ = extract_features(imgs_te)
        Atr = augment(imgs_tr)
        faug, _, _ = extract_features(Atr)
        np.savez(Xf, ftr=ftr, fte=fte, faug=faug, y=y, out_names=np.array(names), target=target)
        print("features", ftr.shape, fte.shape, faug.shape, "outputs", names, "target", target)
        if args.stage == "features":
            return
    d = np.load(Xf, allow_pickle=True)
    ftr, fte, faug, y = d["ftr"], d["fte"], d["faug"], d["y"]
    print("loaded", ftr.shape, fte.shape, faug.shape)

    sc = StandardScaler().fit(faug)
    Ftr = sc.transform(ftr)
    Fte = sc.transform(fte)
    Faug = sc.transform(faug)
    y_aug = np.tile(y, 4)

    counts = np.bincount(y, minlength=10)
    test_counts = np.round(counts / counts.sum() * len(te)).astype(int)
    test_counts[-1] += len(te) - test_counts.sum()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_names = ["lr_0.1", "lr_1", "lr_10", "lr_1_nw", "lr_10_nw", "svc_1", "svc_10", "svc_1_nw", "lda"]
    results = []
    for name in model_names:
        accs, f1s, f1a = [], [], []
        for itr, iva in skf.split(Ftr, y):
            m = make_model(name)
            # train on augmented features of training folds (4x per image)
            sel = np.concatenate([itr + k * len(y) for k in range(4)])
            m.fit(Faug[sel], y_aug[sel])
            pred = m.predict(Ftr[iva])
            proba = m.predict_proba(Ftr[iva])
            vc = np.round(counts / counts.sum() * len(iva)).astype(int)
            vc[-1] += len(iva) - vc.sum()
            alloc = allocate_by_prior(proba, vc)
            accs.append(accuracy_score(y[iva], pred))
            f1s.append(f1_score(y[iva], pred, average="macro"))
            f1a.append(f1_score(y[iva], alloc, average="macro"))
        line = "%s acc %.4f macroF1 %.4f alloc %.4f" % (name, np.mean(accs), np.mean(f1s), np.mean(f1a))
        print(line)
        results.append(line)
    open(os.path.join(OUT, "_deep_cv.txt"), "w", encoding="utf-8").write("\n".join(results))

    if args.stage in ("submit", "all"):
        best = max(results, key=lambda s: float(s.split("alloc ")[1]))
        best_name = best.split()[0]
        print("best", best_name)
        m = make_model(best_name)
        m.fit(Faug, y_aug)
        proba = m.predict_proba(Fte)
        pred = allocate_by_prior(proba, test_counts)
        sub = os.path.join(OUT, "submission.csv")
        with open(os.path.join(BASE, "sample_submission.csv"), encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for r, p in zip(rows, pred):
            r["label"] = str(int(p))
        with open(sub, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "label"])
            w.writeheader()
            w.writerows(rows)
        print("wrote", sub)

if __name__ == "__main__":
    main()
