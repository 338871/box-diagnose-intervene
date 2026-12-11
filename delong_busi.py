#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired test of fusion vs components on BUSI (larger positive set)."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata, norm
from transformers import SamModel
from feat4 import make_boxes, load_gt, tight_box

OUT = "/root/box_robust/out"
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
        return (torch.from_numpy(np.concatenate([e, m[None], ring64(m)[None]], 0)),
                torch.tensor(float(self.rows[i]["kappa"] < 0.5)))


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(258, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


def prep(d):
    d = d.copy(); d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20); return d


def paired(y, s1, s2):
    pos, neg = y == 1, y == 0
    def comp(s):
        V10 = np.array([np.mean(s[neg] < v) + 0.5 * np.mean(s[neg] == v) for v in s[pos]])
        V01 = np.array([np.mean(s[pos] > v) + 0.5 * np.mean(s[pos] == v) for v in s[neg]])
        return V10, V01
    a1, b1 = comp(s1); a2, b2 = comp(s2)
    m, n = pos.sum(), neg.sum()
    S10 = np.cov(np.vstack([a1, a2])); S01 = np.cov(np.vstack([b1, b2]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    d = a1.mean() - a2.mean(); z = d / np.sqrt(max(var, 1e-12))
    return d, z, 2 * (1 - norm.cdf(abs(z)))


# ---- train on ISIC ----
f3 = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
embs = {n: np.load(f"/root/box_robust/emb_cache/{n}.npy") for n in f3.image.unique()
        if os.path.exists(f"/root/box_robust/emb_cache/{n}.npy")}
rows, boxes = [], []
for name, grp in f3.groupby("image", sort=False):
    gp = f"/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth/{name}_segmentation.png"
    if not os.path.exists(gp) or name not in embs:
        continue
    g = load_gt(gp)
    if g.sum() < 50:
        continue
    bx = make_boxes(tight_box(g))
    for _, r in grp.iterrows():
        if r["tier"] in bx and r["idx"] < 500:
            boxes.append(bx[r["tier"]]); rows.append(r.to_dict())
tr = f3[f3.idx < 500]
med = tr[F].median()
ytr = (tr.kappa < 0.5).astype(int)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), ytr,
                                                         sample_weight=np.where(ytr == 1, 6.0, 1.0))
head = Head().to(DEV)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
trd = DataLoader(DS(rows, embs, boxes), batch_size=16, shuffle=True, num_workers=2)
for _ in range(6):
    head.train()
    for x, yy in trd:
        opt.zero_grad(); loss = lossf(head(x.to(DEV)).squeeze(1), yy.to(DEV))
        loss.backward(); opt.step()
print("trained", flush=True)

# ---- BUSI ----
fb = prep(pd.read_csv(os.path.join(OUT, "features_busi.csv")))
sam = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").cuda().eval()
bembs, brows, bboxes = {}, [], []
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
    bx = make_boxes(tight_box(g))
    for _, r in grp.iterrows():
        if r["tier"] in bx:
            bboxes.append(bx[r["tier"]]); brows.append(r.to_dict())
    if (i + 1) % 200 == 0:
        print("emb", i + 1, flush=True)

yb = np.array([float(r["kappa"] < 0.5) for r in brows])
fb[F] = fb[F].fillna(med)
fidx = {(r["image"], r["tier"]): i for i, r in fb.iterrows()}
pb = clf.predict_proba(fb[F].iloc[[fidx[(r["image"], r["tier"])] for r in brows]])[:, 1]
head.eval(); dl = DataLoader(DS(brows, bembs, bboxes), batch_size=32, num_workers=2)
ps = []
with torch.no_grad():
    for x, _ in dl:
        ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
ph = np.concatenate(ps)
pf = 0.5 * (rankdata(pb) / len(yb) + rankdata(ph) / len(yb))
np.save(os.path.join(OUT, "busi_probs.npy"), np.vstack([pb, ph, pf, yb]))

print("BUSI n=%d pos=%d" % (len(yb), yb.sum()))
for tag, s in [("GBM", pb), ("head", ph), ("fusion", pf)]:
    print("  %-8s AUC %.4f" % (tag, roc_auc_score(yb, s)))
for tag, s in [("fusion - GBM", pf), ("head - GBM", ph)]:
    d, z, p = paired(yb, s, pb)
    print("  %-14s Delta %.4f  z %.2f  p %.2e" % (tag, d, z, p))

rng = np.random.default_rng(0); B = 1000; idx = np.arange(len(yb))
d_fg = []
for _ in range(B):
    s = rng.choice(idx, len(idx), replace=True)
    if yb[s].sum() < 2 or yb[s].sum() == len(s):
        continue
    d_fg.append(roc_auc_score(yb[s], pf[s]) - roc_auc_score(yb[s], pb[s]))
v = np.array(d_fg)
print("  bootstrap fusion-GBM: Delta %.4f  95%% CI [%.4f, %.4f]  p(<=0) %.3f" %
      (v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5), (v <= 0).mean()))
