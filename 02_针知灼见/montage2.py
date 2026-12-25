# -*- coding: utf-8 -*-
"""Zoomed montage around the needle insertion area (1920x1080 originals)."""
import os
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

picks = [0, 10, 24, 26, 28, 30, 35, 40, 45, 50, 53, 56]

# needle area in 1920x1080: roughly x 1050-1550, y 330-700
x0, x1, y0, y1 = 1050, 1550, 330, 700

fig, axes = plt.subplots(3, 4, figsize=(22, 14))
for ax, idx in zip(axes.flat, picks):
    name = f"{idx}.jpg"
    im = Image.open(os.path.join(TRAIN_IMG, name))
    crop = im.crop((x0, y0, x1, y1))
    ax.imshow(crop)
    ax.set_title(f"{name}  depth={labels[name]:.3f}", fontsize=14)
    ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "montage_needle.png"), dpi=90)
print("saved")
