#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Strict split, fixed: feature branch read straight from the published CSVs; head on the same rows."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from feat4 import make_boxes, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"; EMB = "/root/box_robust/emb_cache"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
IMG_DIR = "/root/box_robust/data/hf_images"; DEV = "cuda"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
BASE = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
        "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
        "iou_score", "ring_sim"]
F3 = pd.read_csv(os.path.join(OUT, "features3.csv"))
print("features3 columns:", F3.columns.tolist(), flush=True)
F = BASE + (["fill"] if "fill" in F3.columns else []) + JIT
print("using", F, flush=True)

f3 = F3.copy()
if "fill" not in f3:
    f3["fill"] = (f3.pred_area / np.maximum(f3.box_area, 1e-6)).clip(0, 20)
tr = f3[(f3.idx < 500) & (f3.tier != "P0_tight")].copy()
tr["y"] = (tr.kappa < 0.5).astype(int)
print("feature training rows", len(tr), "pos", int(tr.y.sum()), flush=True)

p1 = pd.read_csv(os.path.join(OUT, "features_p1.csv"))
if "fill" not in p1:
    p1["fill"] = (p1.pred_area / np.maximum(p1.box_area, 1e-6)).clip(0, 20)
te = p1[p1.idx >= 500].copy()
te["y"] = (te.kappa < 0.5).astype(int)
print("test rows", len(te), "pos", int(te.y.sum()), flush=True)

med = tr[F].median()
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
clf.fit(tr[F].fillna(med), tr.y)
p_feat = clf.predict_proba(te[F].fillna(med))[:, 1]
print("  feature AUC %.3f" % roc_auc_score(te.y, p_feat), flush=True)

# ---- head on the same images ----
def bmask64(b):
    m = np.zeros((1024, 1024), np.uint8)
    x0, y0, x1, y1 = np.round(b).astype(int)
    m[max(0, y0):min(1024, y1), max(0, x0):min(1024, x1)] = 1
    return cv2.resize(m, (64, 64), interpolation=cv2.INTER_NEAREST).astype(np.float32)

def ring64(m):
    d = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return np.clip(d - m, 0, 1)

class DS(Dataset):
    def __init__(self, rows, embs, boxes, ys):
        self.rows, self.embs, self.boxes, self.ys = rows, embs, boxes, ys
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        e = self.embs[self.rows[i]].astype(np.float32)
        m = bmask64(self.boxes[i])
        x = np.concatenate([e, m[None], ring64(m)[None]], 0)
        return torch.from_numpy(x), torch.tensor(float(self.ys[i]))

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(258, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 1)
    def forward(self, x): return self.fc(self.net(x).flatten(1))

embs = {n: np.load(os.path.join(EMB, n + ".npy")) for n in f3.image.unique()
        if os.path.exists(os.path.join(EMB, n + ".npy"))}

rows, boxes, ys = [], [], []
for name, grp in tr.groupby("image", sort=False):
    gp = os.path.join(GT, name + "_segmentation.png")
    if not os.path.exists(gp) or name not in embs:
        continue
    g = load_gt(gp)
    if g.sum() < 50:
        continue
    bx = make_boxes(tight_box(g))
    for _, r in grp.iterrows():
        if r["tier"] in bx:
            rows.append(name); boxes.append(bx[r["tier"]]); ys.append(float(r["kappa"] < 0.5))
print("head training rows", len(rows), flush=True)

trd = DataLoader(DS(rows, embs, boxes, ys), batch_size=16, shuffle=True, num_workers=2)
head = Head().to(DEV)
opt = torch.optim.Adam(head.parameters(), lr=1e-3)
lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
for ep in range(8):
    head.train()
    for x, y in trd:
        opt.zero_grad(); l = lossf(head(x.to(DEV)).squeeze(1), y.to(DEV)); l.backward(); opt.step()
    print("epoch", ep, "done", flush=True)

pb = pd.read_csv(os.path.join(OUT, "p1_boxes.csv")).set_index("image")
trows, tboxes, tys = [], [], []
for _, r in te.iterrows():
    nm = r["image"]
    if nm not in pb.index or not np.isfinite(pb.loc[nm].x0) or nm not in embs:
        continue
    im = cv2.imread(os.path.join(IMG_DIR, nm + ".jpg"))
    h, w = im.shape[:2]
    b = np.array([pb.loc[nm].x0, pb.loc[nm].y0, pb.loc[nm].x1, pb.loc[nm].y1], float)
    tboxes.append(clip_box(b * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h])))
    trows.append(nm); tys.append(int(r["y"]))
print("head test rows", len(trows), flush=True)

head.eval(); ps = []
with torch.no_grad():
    for x, y in DataLoader(DS(trows, embs, tboxes, tys), batch_size=32, num_workers=2):
        ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
p_head = np.concatenate(ps)
p_feat2 = p_feat[:len(trows)]

from scipy.stats import rankdata
r_h = rankdata(p_head) / len(p_head); r_f = rankdata(p_feat2) / len(p_feat2)
y2 = np.array(tys)
print("\n== strict split, fixed feature branch ==", flush=True)
print("  feature  AUC %.3f" % roc_auc_score(y2, p_feat2), flush=True)
print("  head     AUC %.3f" % roc_auc_score(y2, p_head), flush=True)
for w in (0.3, 0.5, 0.7):
    print("  fusion w=%.1f AUC %.3f" % (w, roc_auc_score(y2, w * r_f + (1 - w) * r_h)), flush=True)
