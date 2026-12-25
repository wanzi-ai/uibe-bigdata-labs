# -*- coding: utf-8 -*-
"""Montage of train images at various depths, cropped around needle area."""
import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package\student_package"
TRAIN_IMG = os.path.join(ROOT, "train", "images")
OUT = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"

labels = {}
with open(os.path.join(ROOT, "train", "train.txt"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        name, val = line.split()
        labels[name] = float(val)

# check sizes
im0 = Image.open(os.path.join(TRAIN_IMG, "0.jpg"))
print("size:", im0.size)

# pick representative ids across label range
picks = [0, 10, 24, 26, 28, 30, 35, 40, 45, 50, 53, 56]

fig, axes = plt.subplots(3, 4, figsize=(20, 12))
for ax, idx in zip(axes.flat, picks):
    name = f"{idx}.jpg"
    im = Image.open(os.path.join(TRAIN_IMG, name))
    arr = np.array(im)
    ax.imshow(arr)
    ax.set_title(f"{name}  depth={labels[name]:.3f}", fontsize=12)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "montage_full.png"), dpi=80)
print("saved montage_full")

# Zoom into needle region (roughly x 550-780, y 200-330 based on earlier views)
fig, axes = plt.subplots(3, 4, figsize=(20, 12))
for ax, idx in zip(axes.flat, picks):
    name = f"{idx}.jpg"
    im = Image.open(os.path.join(TRAIN_IMG, name))
    arr = np.array(im)
    crop = arr[180:360, 520:820]
    ax.imshow(crop)
    ax.set_title(f"{name}  depth={labels[name]:.3f}", fontsize=12)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "montage_zoom.png"), dpi=80)
print("saved montage_zoom")
