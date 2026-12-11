#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export Kvasir-SEG parquet -> jpg/png, then extract P0/P2 features with MedSAM."""
import glob, io, os, sys
sys.path.insert(0, "/root/box_robust/code")
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from transformers import SamModel
from feat4 import IMG, MEAN, STD, bmask, dice, base_feats, clip_box, p2_box, tight_box

ROOT = "/root/box_robust/data/kvasir"
IMG_DIR = os.path.join(ROOT, "images")
MSK_DIR = os.path.join(ROOT, "masks")


def export():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(MSK_DIR, exist_ok=True)
    df = pd.read_parquet(os.path.join(ROOT, "data", "train-00000-of-00001-7a33e3aba9046bad.parquet"))
    dv = pd.read_parquet(os.path.join(ROOT, "data", "validation-00000-of-00001-4d65c2d2950bdc96.parquet"))
    n = 0
    for split, d in [("train", df), ("val", dv)]:
        for i, r in d.iterrows():
            def by(v):
                return v["bytes"] if isinstance(v, dict) else v
            im = Image.open(io.BytesIO(by(r["image"]))).convert("RGB")
            mk = Image.open(io.BytesIO(by(r["annotation"]))).convert("L")
            name = "%s_%04d" % (split, i)
            im.save(os.path.join(IMG_DIR, name + ".jpg"), quality=95)
            mk.save(os.path.join(MSK_DIR, name + ".png"))
            n += 1
    print("exported", n)


def main():
    dev = "cuda"
    model = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").to(dev).eval()
    files = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")))
    rows = []
    for ip in files:
        name = os.path.splitext(os.path.basename(ip))[0]
        gp = os.path.join(MSK_DIR, name + ".png")
        img = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        m = cv2.imread(gp, cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(m, (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 127
        if g.sum() < 50:
            continue
        boxes = {"P0_tight": tight_box(g)}
        pb = p2_box(img)
        if pb is not None:
            boxes["P2"] = clip_box(pb * np.array([IMG / w, IMG / h, IMG / w, IMG / h]))
        names = list(boxes)
        allb = [boxes[k] for k in names]
        x = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        xin = (x.astype(np.float32) - MEAN) / STD
        pv = torch.from_numpy(np.ascontiguousarray(xin.transpose(2, 0, 1))).unsqueeze(0).to(dev)
        bb = torch.from_numpy(np.stack(allb).astype(np.float32)).unsqueeze(0).to(dev)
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
    pd.DataFrame(rows).to_csv("/root/box_robust/out/features_kvasir.csv", index=False)
    print("saved", len(rows))


if __name__ == "__main__":
    if not os.path.exists(os.path.join(IMG_DIR)):
        export()
    if len(glob.glob(os.path.join(IMG_DIR, "*.jpg"))) == 0:
        export()
    main()
