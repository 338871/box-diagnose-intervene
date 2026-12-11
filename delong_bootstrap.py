#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Paired bootstrap + DeLong-style tests for the detector comparisons.

Run on a GPU box (needs the cached embeddings):
    python3 delong_bootstrap.py

Outputs:
  - AUC with 95% CI (percentile bootstrap over images)
  - paired differences (fusion - GBM, head - GBM) with CI and one-sided p
  - DeLong variance approximation as a cross-check
"""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
from feat4 import make_boxes, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"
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
        self.net = nn.Sequential(nn.Conv2d(258, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                 nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))


def prep(d):
    d = d.copy(); d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20); return d


def delong_var(y, s):
    """DeLong variance of a single AUC (fast O(n log n) via rank sums)."""
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    # placement values
    V10 = np.array([(neg < v).mean() + 0.5 * (neg == v).mean() for v in pos])
    V01 = np.array([(pos > v).mean() + 0.5 * (pos == v).mean() for v in neg])
    auc = V10.mean()
    var = V10.var(ddof=1) / m + V01.var(ddof=1) / n
    return auc, var


def paired_delong(y, s1, s2):
    """DeLong test for two correlated AUCs."""
    pos, neg = y == 1, y == 0
    def comp(s):
        V10 = np.array([np.mean(s[neg] < v) + 0.5 * np.mean(s[neg] == v) for v in s[pos]])
        V01 = np.array([np.mean(s[pos] > v) + 0.5 * np.mean(s[pos] == v) for v in s[neg]])
        return V10, V01
    a1, b1 = comp(s1); a2, b2 = comp(s2)
    m, n = pos.sum(), neg.sum()
    S10 = np.cov(np.vstack([a1, a2]))
    S01 = np.cov(np.vstack([b1, b2]))
    var = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    d = a1.mean() - a2.mean()
    from scipy.stats import norm
    z = d / np.sqrt(max(var, 1e-12))
    return d, z, 2 * (1 - norm.cdf(abs(z)))


def main():
    f3 = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
    embs = {n: np.load(f"/root/box_robust/emb_cache/{n}.npy") for n in f3.image.unique()
            if os.path.exists(f"/root/box_robust/emb_cache/{n}.npy")}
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
    tr = f3[f3.idx < 500]
    med = tr[F].median()
    y = (tr.kappa < 0.5).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                         random_state=0).fit(tr[F].fillna(med), y,
                                                             sample_weight=np.where(y == 1, 6.0, 1.0))
    head = Head().to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
    trd = DataLoader(DS(rows, embs, boxes), batch_size=16, shuffle=True, num_workers=2)
    for _ in range(6):
        head.train()
        for x, yy in trd:
            opt.zero_grad(); loss = lossf(head(x.to(DEV)).squeeze(1), yy.to(DEV))
            loss.backward(); opt.step()

    p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
    bx = pd.read_csv(os.path.join(OUT, "p1_boxes.csv")).set_index("image")
    rp, bp = [], []
    for _, r in p1.iterrows():
        n = r["image"]
        if n not in embs or n not in bx.index or not np.isfinite(bx.loc[n].x0):
            continue
        im = cv2.imread(os.path.join(IMGS, n + ".jpg")); h, w = im.shape[:2]
        b = np.array([bx.loc[n].x0, bx.loc[n].y0, bx.loc[n].x1, bx.loc[n].y1], float)
        bp.append(clip_box(b * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h]))); rp.append(r.to_dict())
    yv = np.array([float(r["kappa"] < 0.5) for r in rp])
    p1[F] = p1[F].fillna(med)
    pg = clf.predict_proba(p1.set_index("image").loc[[r["image"] for r in rp]][F])[:, 1]
    head.eval(); dl = DataLoader(DS(rp, embs, bp), batch_size=32, num_workers=2)
    ps = []
    with torch.no_grad():
        for x, _ in dl:
            ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
    ph = np.concatenate(ps)
    pf = 0.5 * (rankdata(pg) / len(yv) + rankdata(ph) / len(yv))

    print("P1: n=%d pos=%d" % (len(yv), yv.sum()))
    for tag, s in [("GBM", pg), ("head", ph), ("fusion", pf)]:
        a, v = delong_var(yv, s)
        print("  %-8s AUC %.4f  DeLong SE %.4f  95%% CI [%.3f, %.3f]" %
              (tag, a, np.sqrt(v), a - 1.96 * np.sqrt(v), a + 1.96 * np.sqrt(v)))
    for tag, s in [("fusion - GBM", pf), ("head - GBM", ph)]:
        ref = pg
        d, z, p = paired_delong(yv, s, ref)
        print("  %-14s Delta %.4f  z %.2f  p %.3f" % (tag, d, z, p))

    # percentile bootstrap as an assumption-light cross-check
    rng = np.random.default_rng(0); B = 2000; idx = np.arange(len(yv))
    ds = {"GBM": [], "head": [], "fusion": []}
    d_fg, d_hg = [], []
    for _ in range(B):
        s = rng.choice(idx, len(idx), replace=True)
        if yv[s].sum() < 2 or yv[s].sum() == len(s):
            continue
        a = roc_auc_score(yv[s], pg[s]); b = roc_auc_score(yv[s], ph[s]); c = roc_auc_score(yv[s], pf[s])
        ds["GBM"].append(a); ds["head"].append(b); ds["fusion"].append(c)
        d_fg.append(c - a); d_hg.append(b - a)
    for k, v in ds.items():
        v = np.array(v)
        print("  %-8s bootstrap mean %.4f  95%% CI [%.4f, %.4f]" % (k, v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5)))
    for tag, v in [("fusion - GBM", d_fg), ("head - GBM", d_hg)]:
        v = np.array(v)
        print("  %-14s Delta %.4f  95%% CI [%.4f, %.4f]  p(Delta<=0) %.3f" %
              (tag, v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5), (v <= 0).mean()))


if __name__ == "__main__":
    main()
