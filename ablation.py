#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ablation table: features / head / fusion, two backbones, on P1 detector boxes."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, torch, torch.nn as nn, cv2
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import rankdata
from feat4 import make_boxes, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
IMGS = "/root/box_robust/data/hf_images"
DEV = "cuda"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
BASE = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
        "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
        "iou_score", "ring_sim", "fill"]
FULL = BASE + JIT
VARIANTS = {
    "GBM full (21)": FULL,
    "GBM w/o jitter (17)": BASE,
    "GBM w/o ring_sim (16)": [f for f in FULL if f != "ring_sim"],
    "GBM w/o model IoU (20)": [f for f in FULL if f != "iou_score"],
}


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


def run_backbone(tag, feat3_csv, feat_p1_csv, emb_dir, boxes_csv="p1_boxes.csv"):
    f3 = pd.read_csv(os.path.join(OUT, feat3_csv))
    EMBD = os.path.join("/root/box_robust", emb_dir)
    embs = {n: np.load(os.path.join(EMBD, n + ".npy")) for n in f3.image.unique()
            if os.path.exists(os.path.join(EMBD, n + ".npy"))}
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
    f3p = prep(f3[f3.idx < 500])
    med = f3p[FULL].median()

    p1 = prep(pd.read_csv(os.path.join(OUT, feat_p1_csv)))
    bx = pd.read_csv(os.path.join(OUT, boxes_csv)).set_index("image")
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

    # head
    head = Head().to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0, device=DEV))
    trd = DataLoader(DS(rows, embs, boxes), batch_size=16, shuffle=True, num_workers=2)
    for ep in range(6):
        head.train()
        for x, yy in trd:
            opt.zero_grad(); loss = lossf(head(x.to(DEV)).squeeze(1), yy.to(DEV))
            loss.backward(); opt.step()
    head.eval()
    dl = DataLoader(DS(rows_p1, embs, boxes_p1), batch_size=32, num_workers=2)
    ps = []
    with torch.no_grad():
        for x, _ in dl:
            ps.append(torch.sigmoid(head(x.to(DEV)).squeeze(1)).cpu().numpy())
    ph = np.concatenate(ps)

    out = {}
    for name, cols in VARIANTS.items():
        g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                           random_state=0).fit(f3p[cols].fillna(med), (f3p.kappa < 0.5).astype(int),
                                                               sample_weight=np.where(f3p.kappa < 0.5, 6.0, 1.0))
        pg = g.predict_proba(p1.set_index("image").loc[[r["image"] for r in rows_p1]][cols].fillna(med))[:, 1]
        out[name] = roc_auc_score(yv, pg)
        if name == "GBM full (21)":
            pg_full = pg
    out["Conv head (embedding)"] = roc_auc_score(yv, ph)
    ens = 0.5 * (rankdata(pg_full) / len(yv) + rankdata(ph) / len(yv))
    out["Fusion (rank)"] = roc_auc_score(yv, ens)
    print("\n== %s, P1 detector boxes (n=%d, pos=%d) ==" % (tag, len(yv), int(yv.sum())))
    for k, v in out.items():
        print("  %-24s AUC %.3f" % (k, v))
    return out


rs = run_backbone("MedSAM ViT-B", "features3.csv", "features_p1.csv", "emb_cache")
ss = run_backbone("SAM ViT-B", "features3_sam.csv", "features_p1_sam.csv", "emb_cache_sam")
pd.DataFrame({"MedSAM": rs, "SAM": ss}).to_csv(os.path.join(OUT, "ablation.csv"))
print("\nsaved ablation.csv")
