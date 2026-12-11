#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fusion validation on SAM ViT-B: GBM on SAM features + conv head on SAM embeddings, evaluated on P1 boxes."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import rankdata
from feat4 import make_boxes, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"
EMB = "/root/box_robust/emb_cache_sam"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
IMGS = "/root/box_robust/data/hf_images"
DEV = "cuda"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT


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
        e = self.embs[self.rows[i]["image"]].astype(np.float32)
        m = bmask64(self.boxes[i])
        return (torch.from_numpy(np.concatenate([e, m[None], ring64(m)[None]], 0)),
                torch.tensor(float(self.rows[i]["kappa"] < 0.5)))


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


def prep(d):
    d = d.copy(); d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20); return d


f3 = pd.read_csv(os.path.join(OUT, "features3_sam.csv"))
embs = {n: np.load(os.path.join(EMB, n + ".npy")) for n in f3.image.unique()
        if os.path.exists(os.path.join(EMB, n + ".npy"))}
print("features3_sam rows", len(f3), "cached emb", len(embs), flush=True)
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

f3p = prep(f3[f3.idx < 500])
med = f3p[F].median()
y = (f3p.kappa < 0.5).astype(int)
w = np.where(y == 1, 6.0, 1.0)
gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(f3p[F].fillna(med), y, sample_weight=w)

head = Head().to(DEV)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
trd = DataLoader(DS(rows, embs, boxes), batch_size=16, shuffle=True, num_workers=2)
for ep in range(6):
    head.train(); tot = 0
    for x, yy in trd:
        opt.zero_grad(); loss = lossf(head(x.to(DEV)).squeeze(1), yy.to(DEV))
        loss.backward(); opt.step(); tot += loss.item()
    print("epoch", ep, "loss %.4f" % (tot / len(trd)), flush=True)

p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1_sam.csv")))
bx = pd.read_csv(os.path.join(OUT, "p1_boxes.csv")).set_index("image")
rows_p1, boxes_p1 = [], []
for _, r in p1.iterrows():
    n = r["image"]
    if n not in embs or n not in bx.index or not np.isfinite(bx.loc[n].x0):
        continue
    im = cv2.imread(os.path.join(IMGS, n + ".jpg"))
    h, w = im.shape[:2]
    b = np.array([bx.loc[n].x0, bx.loc[n].y0, bx.loc[n].x1, bx.loc[n].y1], float)
    boxes_p1.append(clip_box(b * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h])))
    rows_p1.append(r.to_dict())
yv = np.array([float(r["kappa"] < 0.5) for r in rows_p1])
p1[F] = p1[F].fillna(med)
pg = gbm.predict_proba(p1.set_index("image").loc[[r["image"] for r in rows_p1]][F])[:, 1]
head.eval(); dl = DataLoader(DS(rows_p1, embs, boxes_p1), batch_size=32, num_workers=2)
ps = []
with torch.no_grad():
    for x, _ in dl:
        ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
ph = np.concatenate(ps)
ens = 0.5 * (rankdata(pg) / len(yv) + rankdata(ph) / len(yv))
print("\n== SAM ViT-B, P1 boxes ==")
print("  n=%d pos=%d | GBM %.3f  head %.3f  fusion %.3f" %
      (len(yv), int(yv.sum()), roc_auc_score(yv, pg), roc_auc_score(yv, ph), roc_auc_score(yv, ens)))
o = np.argsort(-ens); k = int(0.2 * len(yv)); tp = yv[o][:k].sum()
print("  fusion top20%% recall %.2f FA %.2f" % (tp / max(yv.sum(), 1), (k - tp) / max((~yv.astype(bool)).sum(), 1)))
