#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ensemble: handcrafted GBM + conv head, evaluated on P1 (cross-source) and BUSI (cross-modal)."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from transformers import SamModel
from feat4 import make_boxes, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"
EMB = "/root/box_robust/emb_cache"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
DEV = "cuda"
IMG = 1024
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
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
        return torch.from_numpy(np.concatenate([e, m[None], ring64(m)[None]], 0)), torch.tensor(0.0)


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


# ---------- train both models on ISIC ----------
f3 = pd.read_csv(os.path.join(OUT, "features3.csv"))
embs = {n: np.load(os.path.join(EMB, n + ".npy")) for n in f3.image.unique()
        if os.path.exists(os.path.join(EMB, n + ".npy"))}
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
class DS2(Dataset):
    def __init__(self, rows, embs, boxes):
        self.rows, self.embs, self.boxes = rows, embs, boxes

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        e = self.embs[self.rows[i]["image"]].astype(np.float32)
        m = bmask64(self.boxes[i])
        return torch.from_numpy(np.concatenate([e, m[None], ring64(m)[None]], 0)), torch.tensor(float(self.rows[i]["kappa"] < 0.5))


trd = DataLoader(DS2(rows, embs, boxes), batch_size=16, shuffle=True, num_workers=2)
for ep in range(6):
    head.train(); tot = 0
    for x, yy in trd:
        opt.zero_grad(); loss = lossf(head(x.to(DEV)).squeeze(1), yy.to(DEV))
        loss.backward(); opt.step(); tot += loss.item()
    print("epoch", ep, "loss %.4f" % (tot / len(trd)), flush=True)


def head_probs(rows_, embs_, boxes_):
    head.eval(); dl = DataLoader(DS2(rows_, embs_, boxes_), batch_size=32, num_workers=2)
    ps = []
    with torch.no_grad():
        for x, _ in dl:
            ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
    return np.concatenate(ps)


def report(tag, p_gbm, p_head, yv):
    from scipy.stats import rankdata
    ens = 0.5 * (rankdata(p_gbm) / len(yv) + rankdata(p_head) / len(yv))
    print("  %-22s n=%d pos=%d | GBM %.3f  head %.3f  rank-ens %.3f" %
          (tag, len(yv), int(yv.sum()), roc_auc_score(yv, p_gbm), roc_auc_score(yv, p_head), roc_auc_score(yv, ens)))


# ---------- P1 ----------
p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
bx = pd.read_csv(os.path.join(OUT, "p1_boxes.csv")).set_index("image")
imgs = {}
rows_p1, boxes_p1 = [], []
for _, r in p1.iterrows():
    n = r["image"]
    if n not in embs:
        continue
    gp = os.path.join(GT, n + "_segmentation.png")
    if not os.path.exists(gp) or n not in bx.index:
        continue
    im = cv2.imread(os.path.join("/root/box_robust/data/hf_images", n + ".jpg"))
    h, w = im.shape[:2]
    b = np.array([bx.loc[n].x0, bx.loc[n].y0, bx.loc[n].x1, bx.loc[n].y1], float)
    boxes_p1.append(clip_box(b * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h])))
    rows_p1.append(r.to_dict())
y1 = np.array([float(r["kappa"] < 0.5) for r in rows_p1])
p1[F] = p1[F].fillna(med)
pg = gbm.predict_proba(p1.set_index("image").loc[[r["image"] for r in rows_p1]][F])[:, 1]
ph = head_probs(rows_p1, embs, boxes_p1)

# ---------- BUSI ----------
fb = prep(pd.read_csv(os.path.join(OUT, "features_busi.csv")))
sam = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").cuda().eval()
bembs, brows, bboxes = {}, [], []
cache = {}
for i, (n, grp) in enumerate(fb.groupby("image", sort=False)):
    ip = f"/root/box_robust/data/busi/images/{n}.jpg"
    gp = f"/root/box_robust/data/busi/masks/{n}.png"
    if not os.path.exists(ip) or not os.path.exists(gp):
        continue
    img = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    x = (cv2.resize(img, (IMG, IMG)).astype(np.float32) - MEAN) / STD
    pv = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).cuda()
    with torch.no_grad():
        bembs[n] = sam.get_image_embeddings(pv)[0].float().cpu().numpy()
    g = load_gt(gp)
    if g.sum() < 50:
        continue
    bxm = make_boxes(tight_box(g))
    for _, r in grp.iterrows():
        if r["tier"] in bxm:
            bboxes.append(bxm[r["tier"]]); brows.append(r.to_dict())
print("BUSI rows", len(brows), flush=True)
yb = np.array([float(r["kappa"] < 0.5) for r in brows])
fb[F] = fb[F].fillna(med)
fb_idx = {(r["image"], r["tier"]): i for i, r in fb.iterrows()}
rows_idx = [fb_idx[(r["image"], r["tier"])] for r in brows]
pb = gbm.predict_proba(fb[F].fillna(med).iloc[rows_idx])[:, 1]
phb = head_probs(brows, bembs, bboxes)

print("\n== ensemble ==")
report("ISIC P1 (cross-source)", pg, ph, y1)
report("BUSI (cross-modal)", pb, phb, yb)
