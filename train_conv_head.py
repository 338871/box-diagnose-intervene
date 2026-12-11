#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conv head on the frozen MedSAM embedding grid: predicts truncation from box context."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from feat4 import make_boxes, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"
EMB = "/root/box_robust/emb_cache"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
IMG_DIR = "/root/box_robust/data/hf_images"
DEV = "cuda"


def bmask64(b):
    m = np.zeros((1024, 1024), np.uint8)
    x0, y0, x1, y1 = np.round(b).astype(int)
    m[max(0, y0):min(1024, y1), max(0, x0):min(1024, x1)] = 1
    return cv2.resize(m, (64, 64), interpolation=cv2.INTER_NEAREST).astype(np.float32)


def ring64(m):
    d = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return np.clip(d - m, 0, 1)


class DS(Dataset):
    def __init__(self, rows, embs, boxes_of):
        self.rows, self.embs, self.boxes = rows, embs, boxes_of

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.embs[r["image"]].astype(np.float32)
        b = self.boxes[i]
        m = bmask64(b)
        x = np.concatenate([e, m[None], ring64(m)[None]], 0)
        return torch.from_numpy(x), torch.tensor(float(r["kappa"] < 0.5))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(258, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


def build(feat_csv, box_source):
    f = pd.read_csv(os.path.join(OUT, feat_csv))
    boxes, rows = [], []
    if box_source == "tiers":
        for name, grp in f.groupby("image", sort=False):
            gp = os.path.join(GT, name + "_segmentation.png")
            if not os.path.exists(gp):
                continue
            g = load_gt(gp)
            if g.sum() < 50:
                continue
            bx = make_boxes(tight_box(g))
            for _, r in grp.iterrows():
                if r["tier"] not in bx:
                    continue
                boxes.append(bx[r["tier"]]); rows.append(r.to_dict())
    else:
        bx = pd.read_csv(os.path.join(OUT, box_source)).set_index("image")
        for _, r in f.iterrows():
            name = r["image"]
            gp = os.path.join(GT, name + "_segmentation.png")
            if not os.path.exists(gp) or name not in bx.index or not np.isfinite(bx.loc[name].x0):
                continue
            im = cv2.imread(os.path.join(IMG_DIR, name + ".jpg"))
            h, w = im.shape[:2]
            b = np.array([bx.loc[name].x0, bx.loc[name].y0, bx.loc[name].x1, bx.loc[name].y1], float)
            boxes.append(clip_box(b * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h])))
            rows.append(r.to_dict())
    return rows, boxes


f3 = pd.read_csv(os.path.join(OUT, "features3.csv"))
names = set(f3.image.unique())
embs = {}
for n in names:
    p = os.path.join(EMB, n + ".npy")
    if os.path.exists(p):
        embs[n] = np.load(p)
print("cached embeddings", len(embs), flush=True)

tr_rows, tr_boxes = build("features3.csv", "tiers")
tr = [(r, b) for r, b in zip(tr_rows, tr_boxes) if r["idx"] < 500 and r["image"] in embs]
va = [(r, b) for r, b in zip(tr_rows, tr_boxes) if 500 <= r["idx"] < 600 and r["image"] in embs]
te_rows, te_boxes = build("features3.csv", "tiers")
te = [(r, b) for r, b in zip(te_rows, te_boxes) if r["idx"] >= 600 and r["image"] in embs]
p1_rows, p1_boxes = build("features_p1.csv", "p1_boxes.csv")
p1 = [(r, b) for r, b in zip(p1_rows, p1_boxes) if r["image"] in embs]
print("train %d val %d test %d p1 %d" % (len(tr), len(va), len(te), len(p1)), flush=True)


def mk(split):
    rows = [x[0] for x in split]; boxes = [x[1] for x in split]
    return DS(rows, embs, boxes)


trd = DataLoader(mk(tr), batch_size=16, shuffle=True, num_workers=2)
head = Head().to(DEV)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
for ep in range(8):
    head.train(); tot = 0
    for x, y in trd:
        opt.zero_grad()
        logit = head(x.to(DEV)).squeeze(1)
        loss = lossf(logit, y.to(DEV))
        loss.backward(); opt.step(); tot += loss.item()
    print("epoch %d loss %.4f" % (ep, tot / len(trd)), flush=True)


def ev(split, tag):
    head.eval()
    d = mk(split); dl = DataLoader(d, batch_size=32, num_workers=2)
    ps, ys = [], []
    with torch.no_grad():
        for x, y in dl:
            ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
            ys.append(y.numpy())
    p = np.concatenate(ps); y = np.concatenate(ys)
    o = np.argsort(-p); k = int(0.2 * len(y)); tp = y[o][:k].sum()
    print("  %-16s n=%4d pos=%4d AUC %.3f  top20%% recall %.2f FA %.2f" %
          (tag, len(y), int(y.sum()), roc_auc_score(y, p), tp / max(y.sum(), 1), (k - tp) / max((~y.astype(bool)).sum(), 1)))


print("\n== conv head ==")
ev(va, "ISIC val")
ev(te, "ISIC held-out")
ev(p1, "ISIC P1 (cross-src)")
