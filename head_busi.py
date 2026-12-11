#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conv head trained on ISIC, evaluated cross-dataset on BUSI (embeddings computed on the fly)."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from transformers import SamModel
from feat4 import make_boxes, load_gt, tight_box

OUT = "/root/box_robust/out"
EMB = "/root/box_robust/emb_cache"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
BUSI_IMG = "/root/box_robust/data/busi/images"
BUSI_GT = "/root/box_robust/data/busi/masks"
DEV = "cuda"
IMG = 1024
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def bmask64(b):
    m = np.zeros((1024, 1024), np.uint8)
    x0, y0, x1, y1 = np.round(b).astype(int)
    m[max(0, y0):min(1024, y1), max(0, x0):min(1024, x1)] = 1
    return cv2.resize(m, (64, 64), interpolation=cv2.INTER_NEAREST).astype(np.float32)


def ring64(m):
    d = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return np.clip(d - m, 0, 1)


class DS(Dataset):
    def __init__(self, rows, embs, boxes):
        self.rows, self.embs, self.boxes = rows, embs, boxes

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        e = self.embs[r["image"]].astype(np.float32)
        m = bmask64(self.boxes[i])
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


# ---- ISIC training data ----
f3 = pd.read_csv(os.path.join(OUT, "features3.csv"))
embs = {}
for n in f3.image.unique():
    p = os.path.join(EMB, n + ".npy")
    if os.path.exists(p):
        embs[n] = np.load(p)
rows, boxes = [], []
for name, grp in f3.groupby("image", sort=False):
    gp = os.path.join(GT, name + "_segmentation.png")
    if not os.path.exists(gp) or name not in embs:
        continue
    g = load_gt(gp)
    if g.sum() < 50:
        continue
    bx = make_boxes(tight_box(g))
    for _, r in grp.iterrows():
        if r["tier"] in bx and r["idx"] < 500:
            boxes.append(bx[r["tier"]]); rows.append(r.to_dict())
print("train", len(rows), flush=True)
trd = DataLoader(DS(rows, embs, boxes), batch_size=16, shuffle=True, num_workers=2)
head = Head().to(DEV)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
for ep in range(6):
    head.train(); tot = 0
    for x, y in trd:
        opt.zero_grad(); loss = lossf(head(x.to(DEV)).squeeze(1), y.to(DEV))
        loss.backward(); opt.step(); tot += loss.item()
    print("epoch", ep, "loss %.4f" % (tot / len(trd)), flush=True)

# ---- BUSI embeddings on the fly ----
sam = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").cuda().eval()
fb = pd.read_csv(os.path.join(OUT, "features_busi.csv"))
brows, bboxes, bembs = [], [], {}
names = sorted(set(fb.image))
print("BUSI images", len(names), flush=True)
for i, n in enumerate(names):
    ip = os.path.join(BUSI_IMG, n + ".jpg")
    gp = os.path.join(BUSI_GT, n + ".png")
    if not os.path.exists(ip) or not os.path.exists(gp):
        continue
    img = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    x = cv2.resize(img, (IMG, IMG)).astype(np.float32)
    x = (x - MEAN) / STD
    pv = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).cuda()
    with torch.no_grad():
        bembs[n] = model_emb = sam.get_image_embeddings(pv)[0].float().cpu().numpy()
    g = load_gt(gp)
    if g.sum() < 50:
        continue
    bx = make_boxes(tight_box(g))
    for _, r in fb[fb.image == n].iterrows():
        if r["tier"] in bx:
            bboxes.append(bx[r["tier"]]); brows.append(r.to_dict())
    if (i + 1) % 200 == 0:
        print("busi emb", i + 1, flush=True)

head.eval()
dl = DataLoader(DS(brows, bembs, bboxes), batch_size=32, num_workers=2)
ps, ys = [], []
with torch.no_grad():
    for x, y in dl:
        ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy()); ys.append(y.numpy())
p = np.concatenate(ps); y = np.concatenate(ys)
o = np.argsort(-p); k = int(0.2 * len(y)); tp = y[o][:k].sum()
print("  BUSI (cross-modal) n=%d pos=%d AUC %.3f  top20%% recall %.2f FA %.2f" %
      (len(y), int(y.sum()), roc_auc_score(y, p), tp / max(y.sum(), 1), (k - tp) / max((~y.astype(bool)).sum(), 1)))
