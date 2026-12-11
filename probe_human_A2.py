#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Probe MedSAM with human-drawn boxes (author annotation) and compute features."""
import os, sys, csv
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, cv2
import torch.nn.functional as Fnn
from transformers import SamModel
from feat4 import IMG, MEAN, STD, bmask, dice, base_feats, load_gt, clip_box

OUT = "/root/box_robust/out"
IMGS = "/root/box_robust/data/hf_images"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
ANN = "/root/box_robust/out/annotations_A2.csv"
DEV = "cuda"

model = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").cuda().eval()

rows = list(csv.DictReader(open(ANN, encoding="utf-8")))
print("annotations:", len(rows), flush=True)

out = []
for i, r in enumerate(rows):
    name = "_".join(r["image"].split("_")[1:]).replace(".jpg", "")
    ip = os.path.join(IMGS, name + ".jpg")
    gp = os.path.join(GT, name + "_segmentation.png")
    if not os.path.exists(ip) or not os.path.exists(gp):
        print("skip", name, flush=True)
        continue
    img = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    g = load_gt(gp)
    if g.sum() < 50:
        continue
    b = np.array([float(r["x0"]), float(r["y0"]), float(r["x1"]), float(r["y1"])])
    b = clip_box(b * np.array([IMG / w, IMG / h, IMG / w, IMG / h]))
    x = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
    xin = (x.astype(np.float32) - MEAN) / STD
    pv = torch.from_numpy(np.ascontiguousarray(xin.transpose(2, 0, 1))).unsqueeze(0).cuda()
    bb = torch.from_numpy(b.astype(np.float32)).reshape(1, 1, 4).cuda()
    with torch.no_grad():
        o = model(pixel_values=pv, input_boxes=bb, multimask_output=False)
        pm = o.pred_masks
        while pm.dim() > 4:
            pm = pm[:, :, 0]
        prob = torch.sigmoid(Fnn.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False)[0])
        pr = (prob > 0.5).cpu().numpy()[0]
        sc = o.iou_scores[0, :, 0].cpu().numpy()
    bm = bmask(b)
    f = base_feats(x, b, pr, prob[0].cpu().numpy(), sc[0])
    kap = float((g & bm).sum() / g.sum())
    n_out = int((g & ~bm).sum())
    mu = float((pr & g & ~bm).sum() / n_out) if n_out > 0 else np.nan
    f.update(dict(image=name, tier="HUMAN", kappa=kap,
                  dice_c=float(dice(pr & bm, g)), dice0=float(dice(pr, g)),
                  lam=float((pr & ~bm).sum() / max(pr.sum(), 1)), n_out=n_out, mu=mu,
                  seconds=float(r.get("seconds", "nan") or "nan")))
    out.append(f)
    if (i + 1) % 48 == 0:
        print("done", i + 1, flush=True)

d = pd.DataFrame(out)
d.to_csv(os.path.join(OUT, "features_human_A2.csv"), index=False)
print("\n== human boxes (author), n=%d ==" % len(d))
print("  kappa      median %.3f  mean %.3f" % (d.kappa.median(), d.kappa.mean()))
print("  Dice_c     mean %.3f   Dice0 mean %.3f" % (d.dice_c.mean(), d.dice0.mean()))
print("  lambda     mean %.4f (%.1f%% of predictions leave the box)" % (d.lam.mean(), 100 * (d.lam > 0).mean()))
print("  mu         mean %.4f over %d truncated cases" % (d.mu.mean(), d.n_out.gt(0).sum()))
print("  severe (k<0.5): %d (%.1f%%)" % ((d.kappa < 0.5).sum(), 100 * (d.kappa < 0.5).mean()))
print("  D_oracle   mean %.3f" % (2 * d.kappa / (1 + d.kappa)).mean())
