#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 7: the same image under four box conditions."""
import os, sys, csv
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, cv2, torch
import torch.nn.functional as Fn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import SamModel
from feat4 import IMG, MEAN, STD, bmask, dice, load_gt, tight_box, clip_box

IMGS = "/root/box_robust/data/hf_images"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
OUT = "/root/box_robust/out/figs_final"
os.makedirs(OUT, exist_ok=True)

ann = {r["image"].split("_", 1)[1].replace(".jpg", ""): r for r in csv.DictReader(open("/root/box_robust/out/annotations_A1.csv", encoding="utf-8"))}
model = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").cuda().eval()


def scale_box(b, f):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = (b[2] - b[0]) * f / 2, (b[3] - b[1]) * f / 2
    return clip_box(np.array([cx - w, cy - h, cx + w, cy + h], float))


def run(img, b):
    x = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
    xin = (x.astype(np.float32) - MEAN) / STD
    pv = torch.from_numpy(np.ascontiguousarray(xin.transpose(2, 0, 1))).unsqueeze(0).cuda()
    bb = torch.from_numpy(b.astype(np.float32)).reshape(1, 1, 4).cuda()
    with torch.no_grad():
        o = model(pixel_values=pv, input_boxes=bb, multimask_output=False)
        pm = o.pred_masks
        while pm.dim() > 4:
            pm = pm[:, :, 0]
        prob = torch.sigmoid(Fn.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False)[0])
        return (prob > 0.5).cpu().numpy()[0], x


# pick three images of different lesion size
import pandas as pd
fh = pd.read_csv("/root/box_robust/out/features_human.csv")
ok = fh[(fh.dice_c > 0.78) & (fh.dice_c < 0.95)]
areas = {}
for nm in ok.image:
    gp = os.path.join(GT, nm + "_segmentation.png")
    if os.path.exists(gp):
        areas[nm] = load_gt(gp).sum()
sel = sorted(areas.items(), key=lambda kv: kv[1])
picks = [sel[len(sel) // 6][0], sel[len(sel) // 2][0], sel[-len(sel) // 6][0]]

cols = ["tight (reference)", "0.6x", "1.5x", "human (author)"]
fig, axes = plt.subplots(len(picks), len(cols), figsize=(2.4 * len(cols), 2.5 * len(picks)))
for r, nm in enumerate(picks):
    img = cv2.cvtColor(cv2.imread(os.path.join(IMGS, nm + ".jpg")), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    big = cv2.resize(img, (IMG, IMG))
    g = load_gt(os.path.join(GT, nm + "_segmentation.png"))
    tb = tight_box(g)
    ar = ann[nm]
    hb = clip_box(np.array([float(ar["x0"]), float(ar["y0"]), float(ar["x1"]), float(ar["y1"])]) *
                  np.array([IMG / w, IMG / h, IMG / w, IMG / h]))
    boxes = [tb, scale_box(tb, 0.6), scale_box(tb, 1.5), hb]
    for c, (name, b) in enumerate(zip(cols, boxes)):
        pred, x = run(img, b)
        bm = bmask(b)
        kap = float((g & bm).sum() / g.sum())
        d = float(dice(pred & bm, g))
        vis = x.copy()
        gp, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, gp, -1, (0, 170, 0), 2)
        pp, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, pp, -1, (220, 40, 40), 2)
        cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (30, 90, 220), 2)
        ax = axes[r, c]
        ax.imshow(vis)
        ax.set_title("%s\n$\\kappa$=%.2f  Dice=%.2f" % (name, kap, d), fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig7_box_grid.png"), dpi=300, bbox_inches="tight")
print("saved fig7_box_grid.png")
