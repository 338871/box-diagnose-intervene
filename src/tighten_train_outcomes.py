#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tightening outcomes on the TRAINING tiers (idx < 500) so a selector can be learned."""
import os, glob
import numpy as np, pandas as pd, cv2, torch, torch.nn.functional as Fn
from transformers import SamModel

ROOT = "/root/box_robust"
OUT = f"{ROOT}/out"
IMG = 1024
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CACHE = f"{ROOT}/emb_cache"
N_IMG = int(os.environ.get("N_IMG", "500"))

model = SamModel.from_pretrained(f"{ROOT}/ckpt/medsam_vit_base").cuda().eval()

f3 = pd.read_csv(f"{OUT}/features3.csv")
sub = f3[f3.idx < N_IMG]
by_img = {k: g for k, g in sub.groupby("image")}


def load_gt(name):
    p = f"{ROOT}/data/gt_clean/ISIC2018_Task1_Test_GroundTruth/{name}_segmentation.png"
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    if m.max() <= 1:
        m = (m > 0).astype(np.uint8) * 255
    return cv2.resize((m > 127).astype(np.uint8), (IMG, IMG), interpolation=cv2.INTER_NEAREST)


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s > 0 else 0.0


def bbox_of_mask(m):
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)


def clip(b):
    return np.array([max(0, b[0]), max(0, b[1]), min(IMG, b[2]), min(IMG, b[3])], np.float32)


def shrink_about(b, s):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = (b[2] - b[0]) * s / 2, (b[3] - b[1]) * s / 2
    return clip(np.array([cx - w, cy - h, cx + w, cy + h], np.float32))


def min_box(b):
    return (b[2] - b[0]) >= 8 and (b[3] - b[1]) >= 8


def predict(emb, box=None, pts=None):
    kw = dict(image_embeddings=emb, multimask_output=False)
    if box is not None:
        kw["input_boxes"] = torch.from_numpy(np.asarray(box, np.float32)).reshape(1, 1, 4).cuda()
    if pts is not None:
        kw["input_points"] = torch.from_numpy(np.asarray(pts, np.float32).reshape(1, 1, -1, 2)).cuda()
        kw["input_labels"] = torch.ones((1, 1, len(pts)), dtype=torch.int64).cuda()
    with torch.no_grad():
        o = model(**kw)
        pm = o.pred_masks
        while pm.dim() > 4:
            pm = pm[:, :, 0]
        return torch.sigmoid(Fn.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False))[0, 0].cpu().numpy()


rows = []
for i, (name, grp) in enumerate(by_img.items()):
    g = load_gt(name)
    cp = os.path.join(CACHE, name + ".npy")
    if g is None or not os.path.exists(cp):
        continue
    emb = torch.from_numpy(np.load(cp)).float().unsqueeze(0).cuda()
    for _, r in grp.iterrows():
        b0 = np.array([r.box_cx - r.box_aspect ** 0.5 * r.box_area ** 0.5 / 2,
                       r.box_cy - r.box_area ** 0.5 / r.box_aspect ** 0.5 / 2,
                       r.box_cx + r.box_aspect ** 0.5 * r.box_area ** 0.5 / 2,
                       r.box_cy + r.box_area ** 0.5 / r.box_aspect ** 0.5 / 2], np.float32) * IMG
        b0 = clip(b0)
        if not min_box(b0):
            continue
        prob = predict(emb, box=b0)
        m0 = prob > 0.5
        rec = dict(image=name, tier=r.tier, kappa=r.kappa,
                   dice_base=dice(m0, g))
        rec["dice_sh9"] = dice(predict(emb, box=shrink_about(b0, 0.9)) > 0.5, g)
        rec["dice_sh19"] = dice(predict(emb, box=shrink_about(b0, 0.8)) > 0.5, g)
        bb = bbox_of_mask(m0)
        if bb is not None and min_box(bb):
            rec["dice_iter1"] = dice(predict(emb, box=bb) > 0.5, g)
        pm50 = prob >= 0.5
        bb50 = bbox_of_mask(pm50)
        if bb50 is not None and min_box(bb50):
            rec["dice_p50"] = dice(predict(emb, box=bb50) > 0.5, g)
        if bb is not None:
            c = np.array([[(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2]], np.float32)
            rec["dice_pt"] = dice(predict(emb, pts=c) > 0.5, g)
        rows.append(rec)
    if (i + 1) % 50 == 0:
        print("done", i + 1, flush=True)

d = pd.DataFrame(rows)
d.to_csv(f"{OUT}/tighten_train.csv", index=False)
print("rows", len(d))
for c in [c for c in d.columns if c.startswith("dice_")]:
    print("  %-12s %.3f" % (c, d[c].mean()))
