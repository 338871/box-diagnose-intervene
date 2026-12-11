#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiment P1-A: can an automatic box tightening recover what a loose detector box costs?

The refinement uses only the image, the box and the model's own output (no ground truth).
"""
import os, glob
import numpy as np, pandas as pd, cv2, torch, torch.nn.functional as Fn
from transformers import SamModel

ROOT = "/root/box_robust"
OUT = f"{ROOT}/out"
IMG = 1024
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CACHE = f"{ROOT}/emb_cache"
N_IMG = int(os.environ.get("N_IMG", "1000"))

model = SamModel.from_pretrained(f"{ROOT}/ckpt/medsam_vit_base").cuda().eval()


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


def shrink_to(b, cx, cy, s):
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
        prob = torch.sigmoid(Fn.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False))[0, 0]
        return prob.cpu().numpy()


rows = []
boxes = pd.read_csv(f"{OUT}/p1_boxes.csv").set_index("image")
files = sorted(glob.glob(f"{ROOT}/data/hf_images/*.jpg"))[:N_IMG]
for i, ip in enumerate(files):
    name = os.path.splitext(os.path.basename(ip))[0]
    g = load_gt(name)
    cp = os.path.join(CACHE, name + ".npy")
    if g is None or not os.path.exists(cp) or name not in boxes.index:
        continue
    r = boxes.loc[name]
    if not np.isfinite(r.x0):
        continue
    img = cv2.imread(ip)
    h0, w0 = img.shape[:2]
    b0 = clip(np.array([r.x0, r.y0, r.x1, r.y1], np.float32) * np.array([IMG / w0, IMG / h0, IMG / w0, IMG / h0]))
    img = cv2.resize(img, (IMG, IMG))
    emb = torch.from_numpy(np.load(cp)).float().unsqueeze(0).cuda()

    def ev(b, pts=None):
        pr = predict(emb, box=b, pts=pts) > 0.5
        return dice(pr, g), pr

    rec = dict(image=name)
    d0, m0 = ev(b0)
    rec["dice_base"] = d0
    # tight reference (oracle upper bound)
    ys, xs = np.where(g)
    bt = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
    rec["dice_tight"] = ev(bt)[0]

    # --- T1: iterative mask-bbox ---
    b, d = b0, d0
    for k in range(1, 4):
        bb = bbox_of_mask(m0 if k == 1 else mprev)
        if bb is None or not min_box(bb):
            rec[f"dice_iter{k}"] = d
            continue
        b = bb
        d, mprev = ev(b)
        rec[f"dice_iter{k}"] = d

    # --- T2: probability percentile crop ---
    prob = predict(emb, box=b0)
    for q in (0.5, 0.75, 0.9):
        pm = prob >= q
        bb = bbox_of_mask(pm)
        if bb is None or not min_box(bb):
            rec[f"dice_p{int(q*100)}"] = d0
            continue
        rec[f"dice_p{int(q*100)}"] = ev(bb)[0]

    # --- T3: fixed shrink about the box centre ---
    for s in (0.9, 0.8, 0.7):
        bb = shrink_about(b0, s)
        rec[f"dice_sh{int((1-s)*100)}"] = ev(bb)[0] if min_box(bb) else d0

    # --- T4: shrink anchored at the mask centroid ---
    cm = bbox_of_mask(m0)
    if cm is not None:
        cx, cy = (cm[0] + cm[2]) / 2, (cm[1] + cm[3]) / 2
        for s in (0.7, 0.5):
            bb = shrink_to(b0, cx, cy, s)
            rec[f"dice_cen{int(s*100)}"] = ev(bb)[0] if min_box(bb) else d0

    # --- T5: point at the mask centroid (reference intervention) ---
    cm = bbox_of_mask(m0)
    if cm is not None:
        c = np.array([[(cm[0] + cm[2]) / 2, (cm[1] + cm[3]) / 2]], np.float32)
        rec["dice_pt"] = ev(b0, pts=c)[0]
        rec["dice_box_pt"] = dice((predict(emb, box=b0, pts=c) > 0.5), g)

    # --- T6: crop-and-zoom (re-encode the image inside the box) ---
    mx = 0.10 * (b0[2] - b0[0]); my = 0.10 * (b0[3] - b0[1])
    cx0, cy0 = int(max(0, b0[0] - mx)), int(max(0, b0[1] - my))
    cx1, cy1 = int(min(IMG, b0[2] + mx)), int(min(IMG, b0[3] + my))
    if cx1 - cx0 >= 16 and cy1 - cy0 >= 16:
        crop = img[cy0:cy1, cx0:cx1]
        xc = cv2.resize(crop, (IMG, IMG)).astype(np.float32)
        pvc = torch.from_numpy(np.ascontiguousarray(((xc - MEAN) / STD).transpose(2, 0, 1))).unsqueeze(0).cuda()
        with torch.no_grad():
            oc = model(pixel_values=pvc, input_boxes=torch.tensor([[[0, 0, IMG - 1, IMG - 1]]], dtype=torch.float32).cuda(),
                       multimask_output=False)
            pmc = oc.pred_masks
            while pmc.dim() > 4:
                pmc = pmc[:, :, 0]
            probc = torch.sigmoid(Fn.interpolate(pmc, size=(IMG, IMG), mode="bilinear", align_corners=False))[0, 0]
        mc = (probc > 0.5).cpu().numpy().astype(np.uint8)
        full = np.zeros((IMG, IMG), np.uint8)
        full[cy0:cy1, cx0:cx1] = cv2.resize(mc, (cx1 - cx0, cy1 - cy0), interpolation=cv2.INTER_NEAREST)
        rec["dice_zoom"] = dice(full.astype(bool), g)
        rec["dice_zoom_pt"] = np.nan

    rows.append(rec)
    if (i + 1) % 100 == 0:
        print("done", i + 1, flush=True)

d = pd.DataFrame(rows)
d.to_csv(f"{OUT}/tighten_p1.csv", index=False)
print("\nn =", len(d))
cols = [c for c in d.columns if c.startswith("dice_")]
for c in cols:
    print("  %-14s %.3f" % (c, d[c].mean()))
best = d[[c for c in cols if c.startswith(("dice_iter", "dice_p", "dice_sh", "dice_cen"))]].max(axis=1)
print("\nbest automatic variant per image: %.3f" % best.mean())
print("fraction where some automatic variant beats the box: %.2f" % (best > d.dice_base + 1e-6).mean())
print("fraction where it beats the point prompt: %.2f" % (best > d.dice_pt + 1e-6).mean())
