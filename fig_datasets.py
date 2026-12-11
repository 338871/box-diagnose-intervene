#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 3: the three datasets."""
import os
import numpy as np, cv2, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/root/box_robust/out/figs_final"
os.makedirs(OUT, exist_ok=True)

SETS = [
    ("ISIC 2018 (dermoscopy)",
     sorted(glob.glob("/root/box_robust/data/hf_images/*.jpg")),
     "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth", "_segmentation.png"),
    ("Kvasir-SEG (endoscopy)",
     sorted(glob.glob("/root/box_robust/data/kvasir/images/*.jpg")),
     "/root/box_robust/data/kvasir/masks", ".png"),
    ("BUSI (ultrasound)",
     sorted(glob.glob("/root/box_robust/data/busi/images/*.jpg")),
     "/root/box_robust/data/busi/masks", ".png"),
]


def load_mask(p):
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.max() <= 1:
        m = (m > 0).astype(np.uint8) * 255
    return (m > 127).astype(np.uint8)


fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
for c, (name, imgs, mdir, suf) in enumerate(SETS):
    picked = 0
    for ip in imgs:
        nm = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(mdir, nm + suf)
        if not os.path.exists(mp):
            continue
        m = load_mask(mp)
        if m is None or m.sum() < 3000 or m.mean()/255 > 0.35:
            continue
        i = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if i is None:
            continue
        i = cv2.resize(i, (512, 512))
        m = cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST)
        cont, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(i, cont, -1, (0, 220, 0), 2)
        ax = axes[picked, c]
        ax.imshow(i); ax.set_xticks([]); ax.set_yticks([])
        if picked == 0:
            ax.set_title(name, fontsize=8)
        picked += 1
        if picked == 2:
            break
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_datasets.png"), dpi=300, bbox_inches="tight")
print("saved fig3_datasets.png")
