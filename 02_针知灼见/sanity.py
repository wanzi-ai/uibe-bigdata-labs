# -*- coding: utf-8 -*-
"""Side-by-side visual sanity check: test frames vs nearest-depth train frames."""
import os
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package"
ROOT = os.path.join(BASE, "student_package")

pairs = [(423, 6.445, 2, 6.423), (441, 0.289, 28, 0.726), (378, None, 45, 1.982)]
# 378: pred ~? check from trajectory; use a mid frame too - replace None after
pairs = [(423, 6.445, 2, 6.423), (441, 0.289, 28, 0.726)]

box = (1000, 380, 1350, 600)
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for r, (tf, tp, trf, trv) in enumerate(pairs):
    im_t = Image.open(os.path.join(ROOT, "test", "images", f"{tf}.jpg")).crop(box)
    im_r = Image.open(os.path.join(ROOT, "train", "images", f"{trf}.jpg")).crop(box)
    axes[r, 0].imshow(im_t)
    axes[r, 0].set_title(f"TEST {tf}.jpg  pred={tp:.2f}mm", fontsize=13)
    axes[r, 0].axis("off")
    axes[r, 1].imshow(im_r)
    axes[r, 1].set_title(f"TRAIN {trf}.jpg  true={trv:.2f}mm", fontsize=13)
    axes[r, 1].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(BASE, "sanity_check.png"), dpi=100)
print("saved")
