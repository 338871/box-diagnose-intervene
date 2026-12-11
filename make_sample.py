#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pick a stratified sample of ISIC test images for clinician box annotation."""
import os, shutil
import numpy as np, pandas as pd

OUT = "/root/box_robust/out"
SRC = "/root/box_robust/data/hf_images"
DST = "/root/box_robust/annotation"
N = 200

os.makedirs(os.path.join(DST, "images"), exist_ok=True)

# use P1 features to get lesion area and contrast per image (one row per image)
f = pd.read_csv(os.path.join(OUT, "features_p1.csv"))
f = f.drop_duplicates("image")
f["area"] = f.gt_area.astype(float)
f["contrast"] = f.contrast.astype(float)

# stratify by lesion area quartile x contrast quartile, 12-13 per cell
f["aq"] = pd.qcut(f.area, 4, labels=False, duplicates="drop")
f["cq"] = pd.qcut(f.contrast, 4, labels=False, duplicates="drop")
rng = np.random.default_rng(0)
picked = []
for a in sorted(f.aq.dropna().unique()):
    for c in sorted(f.cq.dropna().unique()):
        cell = f[(f.aq == a) & (f.cq == c)]
        k = max(1, int(round(N / (f.aq.nunique() * f.cq.nunique()))))
        idx = rng.choice(len(cell), size=min(k, len(cell)), replace=False)
        picked.extend(cell.iloc[idx].image.tolist())
picked = picked[:N]

rows = []
for i, name in enumerate(picked):
    src = os.path.join(SRC, name + ".jpg")
    if not os.path.exists(src):
        continue
    dst = os.path.join(DST, "images", "%03d_%s.jpg" % (i + 1, name))
    shutil.copyfile(src, dst)
    rows.append(dict(case_id=i + 1, image=name))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(DST, "case_list.csv"), index=False)
print("selected", len(df), "images ->", DST)
print(df.head().to_string(index=False))
