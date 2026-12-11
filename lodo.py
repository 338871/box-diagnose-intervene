#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Leave-one-dataset-out: train the detector on Kvasir or BUSI, test on the others."""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

OUT = "/root/box_robust/out"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT


def prep(d):
    d = d.copy(); d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20); return d


def fit(train, med):
    y = (train.kappa < 0.5).astype(int)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                          random_state=0).fit(train[F].fillna(med), y,
                                                              sample_weight=np.where(y == 1, 6.0, 1.0))


def auc_on(clf, d, med):
    d = d.copy(); d[F] = d[F].fillna(med)
    t = (d.kappa < 0.5).astype(int).values
    if t.sum() == 0 or t.sum() == len(t):
        return float("nan")
    return roc_auc_score(t, clf.predict_proba(d[F])[:, 1])


isic = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
isic_tr = isic[isic.idx < 500]
med_i = isic_tr[F].median().fillna(0.0)
kv = prep(pd.read_csv(os.path.join(OUT, "features3_kvasir.csv")))
bu = prep(pd.read_csv(os.path.join(OUT, "features_busi.csv")))
p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
kv_p2 = prep(pd.read_csv(os.path.join(OUT, "features_kvasir.csv")))
kv_p2 = kv_p2[kv_p2.tier == "P2"]

print("rows: ISIC-train %d  Kvasir %d  BUSI %d  P1 %d" % (len(isic_tr), len(kv), len(bu), len(p1)), flush=True)

# train on Kvasir
med_k = kv[F].median().fillna(0.0)
clf_k = fit(kv, med_k)
print("\n== trained on Kvasir ==")
print("  ISIC P1 (unseen dataset): AUC %.3f" % auc_on(clf_k, p1, med_k))
print("  BUSI      (unseen dataset): AUC %.3f" % auc_on(clf_k, bu, med_k))
print("  Kvasir P2 (in-domain):     AUC %.3f" % auc_on(clf_k, kv_p2, med_k))

# train on BUSI
med_b = bu[F].median().fillna(0.0)
clf_b = fit(bu, med_b)
print("\n== trained on BUSI ==")
print("  ISIC P1 (unseen dataset): AUC %.3f" % auc_on(clf_b, p1, med_b))
print("  Kvasir    (unseen dataset): AUC %.3f" % auc_on(clf_b, kv, med_b))

# reference: trained on ISIC
clf_i = fit(isic_tr, med_i)
print("\n== trained on ISIC (reference) ==")
print("  ISIC P1:  AUC %.3f" % auc_on(clf_i, p1, med_i))
print("  BUSI:     AUC %.3f" % auc_on(clf_i, bu, med_i))
print("  Kvasir:   AUC %.3f" % auc_on(clf_i, kv, med_i))
