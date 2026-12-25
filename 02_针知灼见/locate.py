# -*- coding: utf-8 -*-
"""Find image size and diff-map to locate needle region."""
import os
import numpy as np
from PIL import Image

ROOT = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package\student_package"
TRAIN_IMG = os.path.join(ROOT, "train", "images")
OUT = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"

lines = []
im0 = Image.open(os.path.join(TRAIN_IMG, "0.jpg"))
lines.append(f"0.jpg size: {im0.size} mode: {im0.mode}")

a0 = np.array(im0).astype(np.float32)
im30 = Image.open(os.path.join(TRAIN_IMG, "30.jpg"))
lines.append(f"30.jpg size: {im30.size}")
a30 = np.array(im30).astype(np.float32)

diff = np.abs(a0 - a30).mean(axis=2)
lines.append(f"diff mean: {diff.mean():.2f}, max: {diff.max():.1f}")

# Find top region of change: split into 20x20 grid, report cells with high diff
H, W = diff.shape
cell = 40
grid = []
for gy in range(0, H, cell):
    for gx in range(0, W, cell):
        d = diff[gy:gy+cell, gx:gx+cell].mean()
        grid.append((d, gx, gy))
grid.sort(reverse=True)
lines.append("Top 15 diff cells (meanDiff, x, y):")
for d, gx, gy in grid[:15]:
    lines.append(f"  {d:6.2f}  x={gx:5d}  y={gy:5d}")

with open(os.path.join(OUT, "size_diff.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("done")
