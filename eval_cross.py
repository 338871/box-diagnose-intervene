#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cross-source / cross-dataset evaluation of the triage model trained on ISIC."""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

OUT = "/root/box_robust/out"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT

def prep(d):
    d = d.copy()
    d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20)
    return d

df = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tr = df[df.idx < 500].copy()
med = tr[F].median()
tr[F] = tr[F].fillna(med)
te_p2 = prep(df[(df.idx >= 600) & (df.tier == "P2")])
p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
kv = prep(pd.read_csv(os.path.join(OUT, "features_kvasir.csv")))

y = (tr.kappa < 0.5).astype(int)
w = np.where(y == 1, 6.0, 1.0)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), y, sample_weight=w)
mk = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                   random_state=0).fit(tr[F].fillna(med), tr.kappa)

def eval_src(d, tag):
    d = d.copy()
    d[F] = d[F].fillna(med)
    p = clf.predict_proba(d[F])[:, 1]
    k = np.clip(mk.predict(d[F]), 0, 1)
    t = (d.kappa < 0.5).values
    auc = roc_auc_score(t, p) if t.sum() and (~t).sum() else np.nan
    rho = pd.Series(k).corr(pd.Series(d.kappa.values), method="spearman")
    o = np.argsort(-p)
    k20 = int(0.2 * len(d))
    tp = t[o][:k20].sum()
    rec20 = tp / max(t.sum(), 1)
    fa20 = (k20 - tp) / max((~t).sum(), 1)
    print("%-22s n=%4d  trunc(κ<.5)=%4d  AUC %.3f  rho %.3f  | top20%% recall %.2f  FA %.2f" %
          (tag, len(d), t.sum(), auc, rho, rec20, fa20))
    return p, k

print("== truncation (κ<0.5) detection, trained on ISIC synthetic+P2 ==")
eval_src(te_p2, "ISIC P2 (in-domain)")
eval_src(p1, "ISIC P1 detector")
kv2 = kv[kv.tier == "P2"]
eval_src(kv2, "Kvasir P2 (cross-dataset)")

print("\n== core quantities on new sources ==")
for tag, d in [("ISIC P1", p1), ("Kvasir P0", kv[kv.tier == "P0_tight"]), ("Kvasir P2", kv2)]:
    tr_ = d[d.n_out > 0]
    mu = (tr_.mu * tr_.n_out).sum() / tr_.n_out.sum() if len(tr_) and tr_.n_out.sum() else np.nan
    print("%-12s n=%4d  Dice %.3f  κ %.3f  λ %.4f  μ(pooled) %.4f  D_oracle %.3f" %
          (tag, len(d), d.dice_c.mean(), d.kappa.mean(), d.lam.mean(), mu, d.D_oracle.mean()))

print("\n== severe-truncation rate by source ==")
for tag, d in [("ISIC P2", te_p2), ("ISIC P1", p1), ("Kvasir P2", kv2)]:
    print("  %-10s κ<.5 %.2f   κ<.9 %.2f   Dice %.2f" % (tag, (d.kappa < .5).mean(), (d.kappa < .9).mean(), d.dice_c.mean()))
