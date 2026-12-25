# -*- coding: utf-8 -*-
"""Ensemble + TTA + optional pseudo-label refinement on deep features."""
import os, sys, csv, argparse
sys.path.insert(0, r"C:\Users\dell\.workbuddy\binaries\python\envs\ort310")
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from scipy.optimize import linear_sum_assignment
from deep_pipeline import load_ids, read_images, preprocess, allocate_by_prior, OUT, BASE, MODEL

import onnxruntime as ort

def extract(imgs, batch=1):
    sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = sess.get_outputs()[0].name
    fs = []
    for i in range(0, len(imgs), batch):
        x = preprocess(imgs[i:i+batch])
        fs.append(sess.run([out], {name: x})[0].reshape(len(x), -1))
    return np.concatenate(fs, axis=0)

def models():
    return [
        ("lr01b", LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced", random_state=0)),
        ("lr1n", LogisticRegression(C=1, max_iter=3000, class_weight=None, random_state=0)),
        ("lr10n", LogisticRegression(C=10, max_iter=3000, class_weight=None, random_state=0)),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ("svc1b", SVC(C=1, gamma="scale", kernel="rbf", probability=True, class_weight="balanced", random_state=0)),
    ]

def fit_predict(train_idx, y_aug, Fa, Fval, Fvalflip, use_flip=True):
    ps = []
    for _, m in models():
        m.fit(Fa[train_idx], y_aug[train_idx])
        p = m.predict_proba(Fval)
        if use_flip:
            p = (p + m.predict_proba(Fvalflip)) / 2
        ps.append(p)
    return np.mean(ps, axis=0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo", action="store_true")
    args = ap.parse_args()
    d = np.load(os.path.join(OUT, "_deep_feats.npz"), allow_pickle=True)
    ftr, fte, faug, y = d["ftr"], d["fte"], d["faug"], d["y"]
    tr, te = load_ids()
    n = len(y)
    fteflip_path = os.path.join(OUT, "_deep_fteflip.npy")
    if os.path.exists(fteflip_path):
        fteflip = np.load(fteflip_path)
    else:
        imgs = read_images("test", te)
        fteflip = extract(imgs[:, :, ::-1, :])
        np.save(fteflip_path, fteflip)
    sc = StandardScaler().fit(faug)
    Ftr, Ftrflip = sc.transform(ftr), sc.transform(faug[n:2*n])
    Fte, Fteflip = sc.transform(fte), sc.transform(fteflip)
    Faug = sc.transform(faug)
    y_aug = np.tile(y, 4)
    counts = np.bincount(y, minlength=10)
    test_counts = np.round(counts / counts.sum() * len(te)).astype(int)
    test_counts[-1] += len(te) - test_counts.sum()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    accs, f1s, f1a = [], [], []
    for itr, iva in skf.split(Ftr, y):
        sel = np.concatenate([itr + k*n for k in range(4)])
        proba = fit_predict(sel, y_aug, Faug, Ftr[iva], Ftrflip[iva])
        if args.pseudo:
            vc = np.round(counts / counts.sum() * len(iva)).astype(int)
            vc[-1] += len(iva) - vc.sum()
            pseudo = allocate_by_prior(proba, vc)
            # add pseudo-labeled validation samples with confidence filter
            conf = proba[np.arange(len(iva)), pseudo]
            keep = conf > np.quantile(conf, 0.5)
            extra = np.where(keep)[0]
            extra_feat = np.concatenate([Ftr[iva][extra], Ftrflip[iva][extra], Faug[itr], Faug[itr+n:2*n], Faug[itr+2*n:3*n], Faug[itr+3*n:4*n]])
            extra_y = np.concatenate([pseudo[extra], np.tile(y[itr], 4)])
            refined = [m for _, m in models()]
            for m in refined:
                m.fit(extra_feat, extra_y)
            ps = []
            for m in refined:
                p = (m.predict_proba(Ftr[iva]) + m.predict_proba(Ftrflip[iva])) / 2
                ps.append(p)
            proba = np.mean(ps, axis=0)
        pred = proba.argmax(axis=1)
        vc = np.round(counts / counts.sum() * len(iva)).astype(int)
        vc[-1] += len(iva) - vc.sum()
        alloc = allocate_by_prior(proba, vc)
        accs.append(accuracy_score(y[iva], pred))
        f1s.append(f1_score(y[iva], pred, average="macro"))
        f1a.append(f1_score(y[iva], alloc, average="macro"))
    line = "pseudo=%s acc %.4f f1 %.4f alloc %.4f" % (args.pseudo, np.mean(accs), np.mean(f1s), np.mean(f1a))
    print(line)
    with open(os.path.join(OUT, "_improve_cv.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")

    if not args.pseudo:
        sel = np.arange(4*n)
        proba = fit_predict(sel, y_aug, Faug, Fte, Fteflip)
        pred = allocate_by_prior(proba, test_counts)
        rows_path = os.path.join(BASE, "sample_submission.csv")
        with open(rows_path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        for r, p in zip(rows, pred):
            r["label"] = str(int(p))
        with open(os.path.join(OUT, "submission.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image_id", "label"])
            w.writeheader()
            w.writerows(rows)
        print("wrote submission")

if __name__ == "__main__":
    main()
