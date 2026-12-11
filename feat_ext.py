#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract triage features for an external box source (e.g. P1 detector boxes)."""
import argparse, glob, os, sys
sys.path.insert(0, "/root/box_robust/code")
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import SamModel
from feat4 import (IMG, MEAN, STD, load_image, load_gt, bmask, dice, base_feats, clip_box)


def main(args):
    dev = "cuda"
    model = SamModel.from_pretrained(args.model).to(dev).eval()
    bx = pd.read_csv(args.boxes).set_index("image")
    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    rows = []
    for ip in files:
        name = os.path.splitext(os.path.basename(ip))[0]
        gp = os.path.join(args.gt, name + "_segmentation.png")
        if name not in bx.index or not os.path.exists(gp):
            continue
        r = bx.loc[name]
        if not np.isfinite(r.x0):
            continue
        img = load_image(ip)
        h, w = img.shape[:2]
        g = load_gt(gp)
        if g.sum() < 50:
            continue
        b = np.array([r.x0, r.y0, r.x1, r.y1], np.float64) * np.array([IMG / w, IMG / h, IMG / w, IMG / h])
        b = clip_box(b)
        bw, bh = b[2] - b[0], b[3] - b[1]
        jits = [clip_box(b + np.array([0.02 * IMG, -0.02 * IMG, 0.02 * IMG, -0.02 * IMG]))]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        jits.append(clip_box(np.array([cx - bw * .515, cy - bh * .515, cx + bw * .515, cy + bh * .515])))
        allb = np.stack([b] + jits).astype(np.float32)
        x = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        xin = (x.astype(np.float32) - MEAN) / STD
        pv = torch.from_numpy(np.ascontiguousarray(xin.transpose(2, 0, 1))).unsqueeze(0).to(dev)
        bb = torch.from_numpy(allb).unsqueeze(0).to(dev)
        with torch.no_grad():
            emb = model.get_image_embeddings(pv)
            out = model(image_embeddings=emb, input_boxes=bb, multimask_output=False)
            pm = out.pred_masks
            while pm.dim() > 4:
                pm = pm[:, :, 0]
            prob = torch.sigmoid(F.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False)[0])
            pr = (prob > 0.5).cpu().numpy()
            sc = out.iou_scores[0, :, 0].cpu().numpy()
        m0, m1, m2 = pr
        jit = [dice(m0, m1), dice(m0, m2), dice(m1, m2)]
        areas = np.array([m0.sum(), m1.sum(), m2.sum()], float)
        bm = bmask(b)
        outd = np.logical_xor(m1, m2) & ~bm
        f = base_feats(x, b, m0, prob[0].cpu().numpy(), sc[0])
        f.update(dict(jit_iou=float(np.mean(jit)), jit_min=float(np.min(jit)),
                      area_cv=float(areas.std() / max(areas.mean(), 1)),
                      outside_disp=float(outd.mean())))
        kap = float((g & bm).sum() / g.sum())
        mout = g & ~bm
        mu = float((m0 & mout).sum() / mout.sum()) if mout.sum() > 0 else np.nan
        f.update(dict(image=name, idx=files.index(ip), tier="P1", kappa=kap,
                      D_oracle=2 * kap / (1 + kap) if kap > 0 else 0.0,
                      dice_c=float(dice(m0 & bm, g)), n_out=int(mout.sum()),
                      mu=mu, lam=float((m0 & ~bm).sum() / max(m0.sum(), 1)),
                      gt_area=int(g.sum()), score=float(r.score)))
        rows.append(f)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/box_robust/ckpt/medsam_vit_base")
    ap.add_argument("--images", default="/root/box_robust/data/hf_images")
    ap.add_argument("--gt", default="/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth")
    ap.add_argument("--boxes", default="/root/box_robust/out/p1_boxes.csv")
    ap.add_argument("--out", default="/root/box_robust/out/features_p1.csv")
    main(ap.parse_args())
