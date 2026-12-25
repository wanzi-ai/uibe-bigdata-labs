# -*- coding: utf-8 -*-
import os

root = r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package\student_package"

out = []
for dirpath, dirnames, filenames in os.walk(root):
    rel = os.path.relpath(dirpath, root)
    # Count files per directory
    out.append(f"[DIR] {rel}  ({len(filenames)} files)")
    if len(filenames) <= 15:
        for f in sorted(filenames):
            fp = os.path.join(dirpath, f)
            size = os.path.getsize(fp)
            out.append(f"      {f}  ({size} bytes)")
    else:
        exts = {}
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            exts[ext] = exts.get(ext, 0) + 1
        sample = sorted(filenames)[:5]
        out.append(f"      extensions: {exts}")
        out.append(f"      sample: {sample}")

with open(r"C:\Users\dell\Desktop\UIBE-课程\大数据与人工智能\needle_student_package\explore_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("done")
