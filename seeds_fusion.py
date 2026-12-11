#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Three-seed run of the embedding head + fusion, on P1 and BUSI (caches BUSI embeddings)."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from transformers import SamModel
from feat4 import make_boxes, load_gt, tight_box, clip_box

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


# ---- BUSI embeddings cache ----
BC = "/root/box_robust/emb_cache_busi"
os.makedirs(BC, exist_ok=True)
fb = prep(pd.read_csv(os.path.join(OUT, "features_busi.csv")))
sam = None
for n in fb.image.unique():
    p = os.path.join(BC, n + ".npy")
    if os.path.exists(p):
        continue
    if sam is None:
        sam = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").cuda().eval()
    ip, gp = f"/root/box_robust/data/busi/images/{n}.jpg", f"/root/box_robust/data/busi/masks/{n}.png"
    if not os.path.exists(ip) or not os.path.exists(gp):
        continue
    img = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    x = (cv2.resize(img, (IMG, IMG)).astype(np.float32) - MEAN) / STD
    pv = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).cuda()
    with torch.no_grad():
        np.save(p, sam.get_image_embeddings(pv)[0].float().cpu().numpy())
print("BUSI embeddings cached", flush=True)

# ---- data ----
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

# P1
p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
bxp = pd.read_csv(os.path.join(OUT, "p1_boxes.csv")).set_index("image")
rp, bp = [], []
for _, r in p1.iterrows():
    n = r["image"]
    if n not in embs or n not in bxp.index or not np.isfinite(bxp.loc[n].x0):
        continue
    im = cv2.imread(f"/root/box_robust/data/hf_images/{n}.jpg"); h, w = im.shape[:2]
    b = np.array([bxp.loc[n].x0, bxp.loc[n].y0, bxp.loc[n].x1, bxp.loc[n].y1], float)
    bp.append(clip_box(b * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h]))); rp.append(r.to_dict())
y1 = np.array([float(r["kappa"] < 0.5) for r in rp])
p1[F] = p1[F].fillna(med)
pg1 = clf.predict_proba(p1.set_index("image").loc[[r["image"] for r in rp]][F])[:, 1]

# BUSI
bembs, brows, bboxes = {}, [], []
for n, grp in fb.groupby("image", sort=False):
    p = os.path.join(BC, n + ".npy")
    gp = f"/root/box_robust/data/busi/masks/{n}.png"
    if not os.path.exists(p) or not os.path.exists(gp):
        continue
    bembs[n] = np.load(p)
    g = load_gt(gp)
    if g.sum() < 50:
        continue
    bx = make_boxes(tight_box(g))
    for _, r in grp.iterrows():
        if r["tier"] in bx:
            bboxes.append(bx[r["tier"]]); brows.append(r.to_dict())
yb = np.array([float(r["kappa"] < 0.5) for r in brows])
fidx = {(r["image"], r["tier"]): i for i, r in fb.iterrows()}
pgb = clf.predict_proba(fb[F].iloc[[fidx[(r["image"], r["tier"])] for r in brows]])[:, 1]
print("P1 %d  BUSI %d" % (len(y1), len(yb)), flush=True)


def probs(split_rows, split_embs, split_boxes):
    head.eval(); dl = DataLoader(DS(split_rows, split_embs, split_boxes), batch_size=32, num_workers=2)
    ps = []
    with torch.no_grad():
        for x, _ in dl:
            ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
    return np.concatenate(ps)


res1, resb = [], []
H1, HB = [], []
for seed in range(3):
    torch.manual_seed(seed); np.random.seed(seed)
    head = Head().to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
    trd = DataLoader(DS(rows, embs, boxes), batch_size=16, shuffle=True, num_workers=2)
    for _ in range(6):
        head.train()
        for x, yy in trd:
            opt.zero_grad(); loss = lossf(head(x.to(DEV)).squeeze(1), yy.to(DEV))
            loss.backward(); opt.step()
    h1 = probs(rp, embs, bp); f1 = 0.5 * (rankdata(pg1) / len(y1) + rankdata(h1) / len(y1))
    hb = probs(brows, bembs, bboxes); fb_ = 0.5 * (rankdata(pgb) / len(yb) + rankdata(hb) / len(yb))
    res1.append((roc_auc_score(y1, h1), roc_auc_score(y1, f1)))
    resb.append((roc_auc_score(yb, hb), roc_auc_score(yb, fb_)))
    H1.append(h1); HB.append(hb)
    print("seed %d  P1 head %.4f fusion %.4f | BUSI head %.4f fusion %.4f" %
          (seed, res1[-1][0], res1[-1][1], resb[-1][0], resb[-1][1]), flush=True)

r1 = np.array(res1); rb = np.array(resb)
print("\nP1   head %.4f ± %.4f   fusion %.4f ± %.4f   GBM fixed %.4f" % (r1[:, 0].mean(), r1[:, 0].std(), r1[:, 1].mean(), r1[:, 1].std(), roc_auc_score(y1, pg1)))
print("BUSI head %.4f ± %.4f   fusion %.4f ± %.4f   GBM fixed %.4f" % (rb[:, 0].mean(), rb[:, 0].std(), rb[:, 1].mean(), rb[:, 1].std(), roc_auc_score(yb, pgb)))

from scipy.stats import norm
def paired(y, s1, s2):
    pos, neg = y == 1, y == 0
    def comp(s):
        V10 = np.array([np.mean(s[neg] < v) + 0.5 * np.mean(s[neg] == v) for v in s[pos]])
        V01 = np.array([np.mean(s[pos] > v) + 0.5 * np.mean(s[pos] == v) for v in s[neg]])
        return V10, V01
    a1, b1 = comp(s1); a2, b2 = comp(s2)
    m, n = pos.sum(), neg.sum()
    S10 = np.cov(np.vstack([a1, a2])); S01 = np.cov(np.vstack([b1, b2]))
    var = (S10[0,0]+S10[1,1]-2*S10[0,1])/m + (S01[0,0]+S01[1,1]-2*S01[0,1])/n
    d = a1.mean()-a2.mean(); z = d/np.sqrt(max(var,1e-12))
    return d, z, 2*(1-norm.cdf(abs(z)))
h1_avg = np.mean(np.vstack(H1), 0); hb_avg = np.mean(np.vstack(HB), 0)
f1_avg = 0.5*(rankdata(pg1)/len(y1)+rankdata(h1_avg)/len(y1))
fb_avg = 0.5*(rankdata(pgb)/len(yb)+rankdata(hb_avg)/len(yb))
print("\\n== paired tests on seed-averaged probabilities ==")
for tag, y, base, head_, fus in [("P1", y1, pg1, h1_avg, f1_avg), ("BUSI", yb, pgb, hb_avg, fb_avg)]:
    print(" ", tag, "GBM %.4f head %.4f fusion %.4f" % (roc_auc_score(y, base), roc_auc_score(y, head_), roc_auc_score(y, fus)))
    for name, s in [("fusion-GBM", fus), ("head-GBM", head_)]:
        d, z, p = paired(y, s, base)
        print("    %-11s Delta %.4f  z %.2f  p %.2e" % (name, d, z, p))
np.savez(os.path.join(OUT, "seed_probs.npz"), y1=y1, pg1=pg1, h1=h1_avg, f1=f1_avg, yb=yb, pgb=pgb, hb=hb_avg, fb=fb_avg)
