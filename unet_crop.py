#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Non-SAM backbone: a compact U-Net applied to the box crop (nnU-Net-style usage of boxes)."""
import os, sys, time
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn
import torch.nn.functional as Fn
from feat4 import IMG, bmask, dice, base_feats, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"
IMGS = "/root/box_robust/data/hf_images"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
DEV = "cuda"
CROP = 256


class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(True))

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.d1 = DoubleConv(3, c); self.d2 = DoubleConv(c, c * 2); self.d3 = DoubleConv(c * 2, c * 4)
        self.d4 = DoubleConv(c * 4, c * 8)
        self.up1 = nn.ConvTranspose2d(c * 8, c * 4, 2, 2); self.c1 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2); self.c2 = DoubleConv(c * 4, c * 2)
        self.up3 = nn.ConvTranspose2d(c * 2, c, 2, 2); self.c3 = DoubleConv(c * 2, c)
        self.out = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        s1 = self.d1(x); s2 = self.d2(Fn.max_pool2d(s1, 2)); s3 = self.d3(Fn.max_pool2d(s2, 2))
        s4 = self.d4(Fn.max_pool2d(s3, 2))
        u = self.c1(torch.cat([self.up1(s4), s3], 1))
        u = self.c2(torch.cat([self.up2(u), s2], 1))
        u = self.c3(torch.cat([self.up3(u), s1], 1))
        return self.out(u)


def crop_box(img, m, b):
    """Crop image and mask to the box, resize to CROP."""
    x0, y0, x1, y1 = np.round(b).astype(int)
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(IMG, x1), min(IMG, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None, None, None
    ci = cv2.resize(img[y0:y1, x0:x1], (CROP, CROP), interpolation=cv2.INTER_LINEAR)
    cm = cv2.resize(m[y0:y1, x0:x1].astype(np.uint8), (CROP, CROP), interpolation=cv2.INTER_NEAREST)
    return ci.astype(np.float32) / 255.0, cm.astype(np.float32), (x0, y0, x1, y1)


def paste(pred, b, shape=IMG):
    out = np.zeros((shape, shape), np.float32)
    x0, y0, x1, y1 = b
    out[y0:y1, x0:x1] = cv2.resize(pred, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return out > 0.5


def main():
    files = sorted(os.listdir(IMGS))
    torch.manual_seed(0)
    net = UNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()

    def batches(idxs, bs=8):
        rng = np.random.default_rng(0)
        order = list(idxs); rng.shuffle(order)
        for i in range(0, len(order) - bs + 1, bs):
            xs, ys = [], []
            for n in order[i:i + bs]:
                name = files[n].replace(".jpg", "")
                gp = os.path.join(GT, name + "_segmentation.png")
                if not os.path.exists(gp):
                    continue
                img = cv2.cvtColor(cv2.imread(os.path.join(IMGS, files[n])), cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG, IMG))
                m = load_gt(gp)
                if m.sum() < 50:
                    continue
                b = tight_box(m)
                # jitter during training for mild robustness
                w, h = b[2] - b[0], b[3] - b[1]
                d = np.random.uniform(-0.05, 0.05, 4) * np.array([w, h, w, h])
                b = clip_box(b + d)
                ci, cm, _ = crop_box(img, m, b)
                if ci is None:
                    continue
                xs.append(ci.transpose(2, 0, 1)); ys.append(cm[None])
            if len(xs) < 2:
                continue
            yield (torch.from_numpy(np.stack(xs)).float().to(DEV),
                   torch.from_numpy(np.stack(ys)).float().to(DEV))

    t0 = time.time()
    for ep in range(12):
        net.train(); tot, cnt = 0, 0
        for x, y in batches(range(0, 600)):
            opt.zero_grad()
            logit = net(x)
            loss = lossf(logit, y) + 1 - (2 * (torch.sigmoid(logit) * y).sum() + 1) / (torch.sigmoid(logit).sum() + y.sum() + 1)
            loss.backward(); opt.step(); tot += loss.item(); cnt += 1
        print("epoch %d loss %.4f  (%.0f s)" % (ep, tot / max(cnt, 1), time.time() - t0), flush=True)
    torch.save(net.state_dict(), os.path.join(OUT, "unet_crop.pt"))

    # ---- evaluation on ISIC tiers + P1 boxes ----
    net.eval()
    from feat4 import make_boxes
    rows = []
    for n in range(600, 1000):
        name = files[n].replace(".jpg", "")
        gp = os.path.join(GT, name + "_segmentation.png")
        if not os.path.exists(gp):
            continue
        img = cv2.cvtColor(cv2.imread(os.path.join(IMGS, files[n])), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG, IMG))
        m = load_gt(gp)
        if m.sum() < 50:
            continue
        for k, b in make_boxes(tight_box(m)).items():
            ci, cm, bb = crop_box(img, m, b)
            if ci is None:
                continue
            with torch.no_grad():
                logit = net(torch.from_numpy(ci.transpose(2, 0, 1)).unsqueeze(0).float().to(DEV))
                prob = torch.sigmoid(logit)[0, 0].cpu().numpy()
            pred = paste(prob, bb)
            bm = bmask(b)
            kap = float((m & bm).sum() / m.sum())
            rows.append(dict(image=name, tier=k, kappa=kap,
                             dice_c=float(dice(pred & bm, m)), dice0=float(dice(pred, m)),
                             lam=float((pred & ~bm).sum() / max(pred.sum(), 1)),
                             n_out=int((m & ~bm).sum())))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "unet_isic.csv"), index=False)
    print("\n== U-Net crop, ISIC held-out ==")
    print(d.groupby("tier").agg(n=("dice_c", "size"), dice=("dice_c", "mean"),
                                kappa=("kappa", "mean"), lam=("lam", "mean")).round(3).to_string())
    print("overall lam %.5f" % d.lam.mean())


if __name__ == "__main__":
    main()
