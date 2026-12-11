#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Image-disjoint evaluation: train on tier boxes of one image fold, test on detector boxes of the other."""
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


def fit_eval(tr, te, tag):
    med = tr[F].median().fillna(0)
    y = (tr.kappa < 0.5).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                         random_state=0).fit(tr[F].fillna(med), y,
                                                             sample_weight=np.where(y == 1, 6.0, 1.0))
    yt = (te.kappa < 0.5).astype(int).values
    p = clf.predict_proba(te[F].fillna(med))[:, 1]
    auc = roc_auc_score(yt, p)
    # recall at a 20% review budget
    k = max(1, int(0.2 * len(te)))
    idx = np.argsort(-p)[:k]
    rec = yt[idx].sum() / max(yt.sum(), 1)
    fa = (1 - yt[idx]).sum() / max((1 - yt).sum(), 1)
    print("  %-34s train %5d  test %4d (pos %3d)  AUC %.3f  recall@20%% %.2f  FA %.2f" %
          (tag, len(tr), len(te), yt.sum(), auc, rec, fa))
    return auc


f3 = prep(pd.read_csv(f"{OUT}/features3.csv"))
p1 = prep(pd.read_csv(f"{OUT}/features_p1.csv"))

print("== image-disjoint splits (train tiers on one half, test detector boxes on the other) ==")
a = []
a.append(fit_eval(f3[f3.idx < 500], p1[p1.idx >= 500], "train imgs 1-500 -> P1 imgs 501-1000"))
a.append(fit_eval(f3[f3.idx >= 500], p1[p1.idx < 500], "train imgs 501-1000 -> P1 imgs 1-500"))
print("  mean AUC over the two folds: %.3f (spread %.3f)" % (np.mean(a), np.max(a) - np.min(a)))

print("\n== reference: the split used in the paper (train tiers 1-500, test all P1 boxes) ==")
fit_eval(f3[f3.idx < 500], p1, "train imgs 1-500 -> P1 all images")

print("\n== strictly disjoint by image AND source: train on tiers 1-500, test P1 501-1000 ==")
print("   (that is fold 1 above; it is the honest counterpart of the 0.972 headline)")
