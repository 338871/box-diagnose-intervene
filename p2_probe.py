#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 probe: heuristic (saliency+Otsu) boxes on real images, then same metrics as W2."""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import SamModel

IMG = 1024
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def load_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("cannot read " + path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def norm_tensor(img):
    img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
    x = (img.astype(np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0)


def load_gt(path):
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError("cannot read " + path)
    m = cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST)
    return m > 127


def p2_box(img):
    """Saliency from border-colour distance -> Otsu -> largest CC -> bbox (original coords)."""
    h, w = img.shape[:2]
    s = 512
    small = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    b = int(0.06 * s)
    ring = np.concatenate([small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
                           small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    d = np.linalg.norm(small.astype(np.float32) - bg, axis=2)
    d = cv2.GaussianBlur(d, (0, 0), 3)
    d = (d - d.min()) / (d.max() - d.min() + 1e-6)
    u8 = (d * 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (u8 > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    comp = (lab == i).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    x, y, ww, hh = cv2.boundingRect(np.vstack(cnts))
    if ww * hh < 0.001 * s * s or ww * hh > 0.95 * s * s:
        return None
    sx, sy = w / s, h / s
    return np.array([x * sx, y * sy, (x + ww) * sx, (y + hh) * sy], dtype=np.float64)


def box_mask_1024(b):
    m = np.zeros((IMG, IMG), dtype=bool)
    x0, y0, x1, y1 = np.round(b).astype(int)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(IMG, x1), min(IMG, y1)
    m[y0:y1, x0:x1] = True
    return m


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def iou_boxes(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter + 1e-9)


def run(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SamModel.from_pretrained(args.model).to(dev).eval()
    imgs = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    if args.limit:
        imgs = imgs[:args.limit]
    print("images", len(imgs), flush=True)
    rows, t0, done = [], time.time(), 0
    for ip in imgs:
        name = os.path.splitext(os.path.basename(ip))[0]
        gp = os.path.join(args.gt, name + "_segmentation.png")
        if not os.path.exists(gp):
            continue
        img = load_image(ip)
        h, w = img.shape[:2]
        g = load_gt(gp)
        ys, xs = np.where(g)
        gt_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)
        pb = p2_box(img)
        if pb is None:
            rows.append(dict(image=name, ok=0))
            continue
        # scale P2 box to 1024 space
        b1024 = pb * np.array([IMG / w, IMG / h, IMG / w, IMG / h])
        bm = box_mask_1024(b1024)
        pv = norm_tensor(img).to(dev)
        bb = torch.from_numpy(b1024.astype(np.float32)).reshape(1, 1, 4).to(dev)
        with torch.no_grad():
            out = model(pixel_values=pv, input_boxes=bb, multimask_output=False)
            pm = out.pred_masks
            while pm.dim() > 4:
                pm = pm[:, :, 0]
            up = F.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0]
            p = (up > 0).cpu().numpy()
        gm = g.sum()
        kap = float((g & bm).sum() / gm)
        d_or = 2 * kap / (1 + kap) if kap > 0 else 0.0
        d0 = float(dice(p, g))
        dc = float(dice(p & bm, g))
        lam = float((p & ~bm).sum() / max(p.sum(), 1))
        mout = g & ~bm
        mo = int(mout.sum())
        mu = float((p & mout).sum() / mo) if mo > 0 else np.nan
        rows.append(dict(image=name, ok=1, kappa=kap, D_oracle=d_or, dice0=d0, dice_c=dc,
                         lam=lam, mu=mu, gleak=dc - d0, ggeo=1 - d_or, gloc=d_or - dc,
                         eff=(dc / d_or if d_or > 0 else np.nan),
                         iou_box=float(iou_boxes(b1024, gt_box)),
                         box_area_ratio=float((b1024[2] - b1024[0]) * (b1024[3] - b1024[1]) /
                                              ((gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1]))),
                         gt_area=int(gm), pred_area=int(p.sum()), n_out=mo))
        done += 1
        if done % 50 == 0:
            el = time.time() - t0
            print("%d  %.1fs/img  eta %.0f min" % (done, el / done, el / done * (len(imgs) - done) / 60), flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/box_robust/ckpt/medsam_vit_base")
    ap.add_argument("--images", default="/root/box_robust/data/hf_images")
    ap.add_argument("--gt", default="/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth")
    ap.add_argument("--out", default="/root/box_robust/out/p2.csv")
    ap.add_argument("--limit", type=int, default=0)
    run(ap.parse_args())
