#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic P0/P2 probe for an arbitrary image+mask folder (ISIC-style naming)."""
import argparse, glob, os, sys
sys.path.insert(0, "/root/box_robust/code")
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import SamModel
from feat4 import IMG, MEAN, STD, bmask, dice, base_feats, clip_box, p2_box, tight_box, make_boxes


def main(a):
    dev = "cuda"
    model = SamModel.from_pretrained(a.model).to(dev).eval()
    files = sorted(glob.glob(os.path.join(a.images, "*.jpg")))
    rows = []
    for ip in files:
        name = os.path.splitext(os.path.basename(ip))[0]
        gp = os.path.join(a.gt, name + a.gt_suffix)
        if not os.path.exists(gp):
            continue
        img = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        g = cv2.resize(cv2.imread(gp, cv2.IMREAD_GRAYSCALE), (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 127
        if g.sum() < 50:
            continue
        if a.tiers == "all":
            boxes = make_boxes(tight_box(g))
        else:
            boxes = {"P0_tight": tight_box(g)}
            pb = p2_box(img)
            if pb is not None:
                boxes["P2"] = clip_box(pb * np.array([IMG / w, IMG / h, IMG / w, IMG / h]))
        names = list(boxes)
        x = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        xin = (x.astype(np.float32) - MEAN) / STD
        pv = torch.from_numpy(np.ascontiguousarray(xin.transpose(2, 0, 1))).unsqueeze(0).to(dev)
        bb = torch.from_numpy(np.stack([boxes[k] for k in names]).astype(np.float32)).unsqueeze(0).to(dev)
        with torch.no_grad():
            emb = model.get_image_embeddings(pv)
            out = model(image_embeddings=emb, input_boxes=bb, multimask_output=False)
            pm = out.pred_masks
            while pm.dim() > 4:
                pm = pm[:, :, 0]
            prob = torch.sigmoid(F.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False)[0])
            pr = (prob > 0.5).cpu().numpy()
            sc = out.iou_scores[0, :, 0].cpu().numpy()
        for j, k in enumerate(names):
            b = boxes[k]
            bm = bmask(b)
            f = base_feats(x, b, pr[j], prob[j].cpu().numpy(), sc[j])
            f.update(dict(jit_iou=np.nan, jit_min=np.nan, area_cv=np.nan, outside_disp=np.nan))
            kap = float((g & bm).sum() / g.sum())
            mout = g & ~bm
            f.update(dict(image=name, tier=k, kappa=kap,
                          D_oracle=2 * kap / (1 + kap) if kap > 0 else 0.0,
                          dice_c=float(dice(pr[j] & bm, g)),
                          lam=float((pr[j] & ~bm).sum() / max(pr[j].sum(), 1)),
                          mu=float((pr[j] & mout).sum() / mout.sum()) if mout.sum() > 0 else np.nan,
                          n_out=int(mout.sum()), gt_area=int(g.sum())))
            rows.append(f)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/box_robust/ckpt/medsam_vit_base")
    ap.add_argument("--images", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--gt_suffix", default="_segmentation.png")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiers", default="p0p2")
    main(ap.parse_args())
