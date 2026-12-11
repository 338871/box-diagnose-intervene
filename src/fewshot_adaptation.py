#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Few-shot target adaptation on the same boxes as Table 3 (Kvasir P2, BUSI tiers without the miss boxes)."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = "/root/box_robust/out"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT


def prep(d):
    d = d.copy()
    d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20)
    for c in F:
        if c not in d:
            d[c] = np.nan
    return d


def fit(train, seed=0):
    med = train[F].median().fillna(0)
    y = (train.kappa < 0.5).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                         random_state=seed).fit(train[F].fillna(med), y,
                                                                sample_weight=np.where(y == 1, 6.0, 1.0))
    return clf, med


f3 = prep(pd.read_csv(f"{OUT}/features3.csv"))
src = f3[f3.idx < 500]

kv = prep(pd.read_csv(f"{OUT}/features_kvasir.csv"))
kv = kv[kv.tier == "P2"]                      # matches the Kvasir row of Table 3
bs = prep(pd.read_csv(f"{OUT}/features_busi.csv"))
bs = bs[~bs.tier.isin(["Mfar"])]              # matches the BUSI row after excluding misses

rng = np.random.default_rng(0)
for name, tgt in [("Kvasir (P2)", kv), ("BUSI (tiers, no misses)", bs)]:
    imgs = np.array(sorted(tgt.image.unique()))
    rng.shuffle(imgs)
    half = len(imgs) // 2
    adapt_pool = tgt[tgt.image.isin(set(imgs[:half]))]
    test = tgt[tgt.image.isin(set(imgs[half:]))]
    yt = (test.kappa < 0.5).astype(int).values
    print(f"\n== {name}: test n={len(test)} (pos {yt.sum()}), adapt pool n={len(adapt_pool)} ==")
    for k in (0, 20, 50, 100, 200):
        aucs, aps = [], []
        for seed in range(3):
            tr = src
            if k > 0:
                pos = adapt_pool[adapt_pool.kappa < 0.5]
                neg = adapt_pool[adapt_pool.kappa >= 0.5]
                n_pos = min(len(pos), max(1, k // 3))
                n_neg = min(len(neg), k - n_pos)
                add = pd.concat([pos.sample(n=n_pos, random_state=seed), neg.sample(n=n_neg, random_state=seed)])
                tr = pd.concat([src, add], ignore_index=True)
            clf, med = fit(tr, seed)
            p = clf.predict_proba(test[F].fillna(med))[:, 1]
            aucs.append(roc_auc_score(yt, p)); aps.append(average_precision_score(yt, p))
        print("  +%3d target boxes: AUC %.3f ± %.3f   PR-AUC %.3f" % (k, np.mean(aucs), np.std(aucs), np.mean(aps)))
