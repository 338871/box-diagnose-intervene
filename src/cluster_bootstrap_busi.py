#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cluster-robust evaluation of the BUSI claim: images, not boxes, are the independent unit."""
import os, math
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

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


tr = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tr = tr[tr.idx < 500]
med = tr[F].median().fillna(0)
ytr = (tr.kappa < 0.5).astype(int)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), ytr,
                                                         sample_weight=np.where(ytr == 1, 6.0, 1.0))

fb = prep(pd.read_csv(os.path.join(OUT, "features_busi.csv")))
p = clf.predict_proba(fb[F].fillna(med))[:, 1]
y = (fb.kappa < 0.5).astype(int).values
img = fb.image.values


def auc(yy, pp):
    return roc_auc_score(yy, pp) if yy.min() != yy.max() else np.nan


def cluster_ci(yy, pp, gg, B=2000, seed=0):
    uniq = np.unique(gg)
    groups = {g: np.flatnonzero(gg == g) for g in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([groups[g] for g in pick])
        if yy[idx].min() == yy[idx].max():
            continue
        out.append(auc(yy[idx], pp[idx]))
    out = np.array(out)
    return out.mean(), np.percentile(out, 2.5), np.percentile(out, 97.5)


print("== rows by tier ==")
print(fb.groupby("tier").agg(n=("kappa", "size"), severe=("kappa", lambda s: int((s < 0.5).sum())),
                             dice=("dice_c", "mean")).round(3).to_string())

print("\nindependent unit: %d images, %d rows" % (fb.image.nunique(), len(fb)))
print("AUC all rows                  %.3f  (n=%d, pos=%d)" % (auc(y, p), len(y), y.sum()))
for drop in (["Mfar"], ["Mfar", "Mtiny"]):
    k = ~fb.tier.isin(drop).values
    print("AUC without %-14s %.3f  (n=%d, pos=%d)" % ("+".join(drop), auc(y[k], p[k]), k.sum(), y[k].sum()))

m, lo, hi = cluster_ci(y, p, img)
print("\ncluster bootstrap over images, all rows : AUC %.3f  95%% CI [%.3f, %.3f]  width %.3f" % (m, lo, hi, hi - lo))
k = ~fb.tier.isin(["Mfar", "Mtiny"]).values
m2, lo2, hi2 = cluster_ci(y[k], p[k], img[k])
print("cluster bootstrap, no miss/fragment rows: AUC %.3f  95%% CI [%.3f, %.3f]  width %.3f" % (m2, lo2, hi2, hi2 - lo2))

n1, n2 = y.sum(), len(y) - y.sum()
a = auc(y, p)
q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
se = math.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2))
print("\nrow-wise Hanley-McNeil (used in the paper): +-%.4f   -> 95%% CI width %.3f" % (1.96 * se, 3.92 * se))
print("design effect of ignoring clustering: %.1fx wider interval when images are resampled" % ((hi - lo) / (3.92 * se)))
