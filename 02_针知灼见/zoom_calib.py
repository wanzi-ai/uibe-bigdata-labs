# -*- coding: utf-8 -*-
"""Full-res zoomed crops of handle/insertion area for calibration."""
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

picks = [0, 28, 45, 56]
x0, x1, y0, y1 = 1000, 1400, 330, 580

fig, axes = plt.subplots(2, 2, figsize=(18, 11))
for ax, idx in zip(axes.flat, picks):
    name = f"{idx}.jpg"
    im = Image.open(os.path.join(TRAIN_IMG, name))
    crop = im.crop((x0, y0, x1, y1))
    ax.imshow(crop, interpolation="nearest")
    ax.set_title(f"{name}  depth={labels[name]:.3f}", fontsize=14)
    ax.grid(True, color="cyan", alpha=0.25, lw=0.5)
    ax.set_xticks(range(0, x1-x0+1, 50))
    ax.set_xticklabels([str(x0+i) for i in range(0, x1-x0+1, 50)], fontsize=8)
    ax.set_yticks(range(0, y1-y0+1, 50))
    ax.set_yticklabels([str(y0+i) for i in range(0, y1-y0+1, 50)], fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "zoom_calib.png"), dpi=100)
print("saved")
