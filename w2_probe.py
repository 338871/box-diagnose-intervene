#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W2 probe: box-error diagnostics for promptable segmentation (MedSAM ViT-B).

For each image x box-tier, records kappa, D_oracle, Dice(C0), Dice(C1),
lambda (leak rate), mu (truncation recovery), G_leak / G_geo / G_loc, efficiency.
"""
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


def tight_box(mask):
    ys, xs = np.where(mask)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float64)


def make_boxes(b):
    x0, y0, x1, y1 = b
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    out = {"P0_tight": b.copy()}
    for s in (0.6, 0.8):
        out["S%02d" % int(s * 100)] = np.array(
            [cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2])
    for s in (1.2, 1.5, 2.0):
        out["L%03d" % int(s * 100)] = np.array(
            [cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2])
    for d in (0.1, 0.2):
        out["D%02d" % int(d * 100)] = b + np.array([d * w, d * h, d * w, d * h])
    rng = np.random.default_rng(0)
    out["J50"] = b + rng.uniform(-0.05, 0.05, size=4) * IMG
    for k, v in out.items():
        v = v.copy()
        v[0] = np.clip(v[0], 0, IMG - 2)
        v[1] = np.clip(v[1], 0, IMG - 2)
        v[2] = np.clip(v[2], v[0] + 1, IMG)
        v[3] = np.clip(v[3], v[1] + 1, IMG)
        out[k] = v
    return out


def box_mask(b):
    m = np.zeros((IMG, IMG), dtype=bool)
    x0, y0, x1, y1 = b.astype(int)
    m[y0:y1, x0:x1] = True
    return m


def dice(p, g):
    s = p.sum() + g.sum()
    if s == 0:
        return 1.0
    return 2.0 * np.logical_and(p, g).sum() / s


def inter_area(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def run(args):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, flush=True)
    model = SamModel.from_pretrained(args.model).to(dev).eval()
    print("model loaded", flush=True)

    imgs = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    if args.limit:
        imgs = imgs[:args.limit]
    print("images:", len(imgs), flush=True)

    rows, t0, done = [], time.time(), 0
    for i, ip in enumerate(imgs):
        name = os.path.splitext(os.path.basename(ip))[0]
        gp = os.path.join(args.gt, name + "_segmentation.png")
        if not os.path.exists(gp):
            print("missing gt", name, flush=True)
            continue
        img = load_image(ip)
        h, w = img.shape[:2]
        g = load_gt(gp)
        if g.sum() < 50:
            continue
        tight = tight_box(g)
        boxes = make_boxes(tight)
        names = list(boxes.keys())
        bb = torch.from_numpy(
            np.stack([boxes[k] for k in names]).astype(np.float32)).unsqueeze(0).to(dev)

        pv = norm_tensor(img).to(dev)
        with torch.no_grad():
            emb = model.get_image_embeddings(pv)
            out = model(image_embeddings=emb, input_boxes=bb, multimask_output=False)
            pm = out.pred_masks
            while pm.dim() > 4:
                pm = pm[:, :, 0]
            if pm.shape[1] != len(names):
                pm = pm.reshape(1, len(names), *pm.shape[-2:])
            up = F.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False)[0]
            preds = (up > 0).cpu().numpy()

        for k, p in zip(names, preds):
            bm = box_mask(boxes[k])
            gm = g.sum()
            kap = float((g & bm).sum() / gm)
            d_or = 2 * kap / (1 + kap) if kap > 0 else 0.0
            d0 = float(dice(p, g))
            dc = float(dice(np.logical_and(p, bm), g))
            lam = float(np.logical_and(p, ~bm).sum() / max(p.sum(), 1))
            mout = np.logical_and(g, ~bm)
            mo = int(mout.sum())
            mu = float(np.logical_and(p, mout).sum() / mo) if mo > 0 else np.nan
            rows.append(dict(
                image=name, tier=k, h=h, w=w,
                kappa=kap, D_oracle=d_or, dice0=d0, dice_c=dc,
                lam=lam, mu=mu, gleak=dc - d0, ggeo=1 - d_or, gloc=d_or - dc,
                eff=(dc / d_or if d_or > 0 else np.nan),
                iou_box=float(inter_area(boxes[k], tight) /
                              (((boxes[k][2] - boxes[k][0]) * (boxes[k][3] - boxes[k][1]))
                               + ((tight[2] - tight[0]) * (tight[3] - tight[1]))
                               - inter_area(boxes[k], tight))),
                gt_area=int(gm), pred_area=int(p.sum()), n_out=int(mo),
            ))
        done += 1
        if done % 20 == 0:
            el = time.time() - t0
            print("%d/%d  %.1fs/img  eta %.0f min" % (done, len(imgs), el / done, el / done * (len(imgs) - done) / 60), flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print("saved", args.out, df.shape, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/box_robust/ckpt/medsam_vit_base")
    ap.add_argument("--images", default="/root/box_robust/data/images")
    ap.add_argument("--gt", default="/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth")
    ap.add_argument("--out", default="/root/box_robust/out/w2.csv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run(args)
