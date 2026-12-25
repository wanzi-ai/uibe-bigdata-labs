# -*- coding: utf-8 -*-
"""Overlay detections on sample frames to verify extraction quality."""
import os
import numpy as np
from PIL import Image
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
ROOT = os.path.join(BASE, "student_package")

HANDLE_ROI = (1000, 350, 1360, 570)
SHAFT_ROI = (990, 400, 1260, 585)


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def detect(a):
    L = lum(a)
    x0, y0, x1, y1 = HANDLE_ROI
    roiL = L[y0:y1, x0:x1]
    roiRGB = a[y0:y1, x0:x1]
    dark = roiL < 105
    rc, gc, bc = roiRGB[..., 0], roiRGB[..., 1], roiRGB[..., 2]
    copper = (rc > 100) & (rc - bc > 45) & (roiL < 165) & (rc - gc < 60)
    hmask = dark | copper
    lab, n = ndimage.label(hmask)
    hx = hy = None
    if n > 0:
        sizes = ndimage.sum(hmask, lab, range(1, n + 1))
        best = int(np.argmax(sizes)) + 1
        ys, xs = np.where(lab == best)
        hx, hy = xs.mean() + x0, ys.mean() + y0
        hmask_full = (lab == best)
    else:
        hmask_full = None

    sx0, sy0, sx1, sy1 = SHAFT_ROI
    sL = L[sy0:sy1, sx0:sx1]
    sRGB = a[sy0:sy1, sx0:sx1]
    mx = sRGB.max(axis=2)
    mn = sRGB.min(axis=2)
    bright = (sL > 185) & ((mx - mn) < 55)
    if hx is not None:
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
        bright &= (xx < hx - 5) | (yy > hy + 5)
    return hx, hy, hmask_full, bright


picks_train = [0, 5, 15, 25, 27, 33, 40, 48, 53, 56]
picks_test = [300, 330, 360, 390, 420, 450, 480, 499]

fig, axes = plt.subplots(3, 6, figsize=(26, 13))
axes = axes.flat
for i in picks_train:
    a = np.array(Image.open(os.path.join(ROOT, "train", "images", f"{i}.jpg"))).astype(np.float32)
    hx, hy, hm, sm = detect(a)
    ax = next(axes)
    x0, y0, x1, y1 = 980, 330, 1420, 600
    crop = a[y0:y1, x0:x1].astype(np.uint8)
    ax.imshow(crop)
    if hm is not None:
        ys, xs = np.where(hm)
        ax.plot(xs + x0 - x0, ys + y0 - y0, "r.", ms=1)
        ax.plot(hx - x0, hy - y0, "bo", ms=6, mfc="none")
    ys, xs = np.where(sm)
    ax.plot(xs + SHAFT_ROI[0] - x0, ys + SHAFT_ROI[1] - y0, "c.", ms=1)
    ax.set_title(f"train {i}", fontsize=11)
    ax.axis("off")
for i in picks_test:
    a = np.array(Image.open(os.path.join(ROOT, "test", "images", f"{i}.jpg"))).astype(np.float32)
    hx, hy, hm, sm = detect(a)
    ax = next(axes)
    x0, y0, x1, y1 = 980, 330, 1420, 600
    crop = a[y0:y1, x0:x1].astype(np.uint8)
    ax.imshow(crop)
    if hm is not None:
        ys, xs = np.where(hm)
        ax.plot(xs + x0 - x0, ys + y0 - y0, "r.", ms=1)
        ax.plot(hx - x0, hy - y0, "bo", ms=6, mfc="none")
    ys, xs = np.where(sm)
    ax.plot(xs + SHAFT_ROI[0] - x0, ys + SHAFT_ROI[1] - y0, "c.", ms=1)
    ax.set_title(f"test {i}", fontsize=11)
    ax.axis("off")

plt.tight_layout()
plt.savefig(os.path.join(BASE, "detection_check.png"), dpi=90)
print("saved")
