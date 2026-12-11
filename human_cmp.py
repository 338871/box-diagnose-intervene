#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare human, detector and heuristic boxes on the same 192 images."""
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


h = prep(pd.read_csv(os.path.join(OUT, "features_human.csv")))
p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
p2 = prep(pd.read_csv(os.path.join(OUT, "features_p2.csv")))
ids = set(h.image)
p1 = p1[p1.image.isin(ids)]
p2 = p2[p2.image.isin(ids)]


def summ(d, name):
    k = d.kappa.values
    dor = 2 * k / (1 + k)
    sev = k < 0.5
    print("%-10s n=%3d  kappa med %.3f mean %.3f  Dice mean %.3f  lam %.4f  mu %.4f  "
          "Doracle %.3f  eff %.3f  severe %.1f%%" %
          (name, len(d), np.median(k), k.mean(), d.dice_c.mean(), d.lam.mean() if "lam" in d else np.nan,
           d.mu.mean() if "mu" in d else np.nan, dor.mean(),
           (d.dice_c / np.maximum(dor, 1e-6)).mean(), 100 * sev.mean()))


print("== same %d images, three box sources ==" % len(ids))
summ(h, "human")
summ(p1, "detector")
summ(p2, "heuristic")

# paired gains on the intersection
m = h[["image", "dice_c", "kappa"]].merge(p1[["image", "dice_c", "kappa"]], on="image",
                                          suffixes=("_h", "_p1"), how="inner")
p2r = p2[["image", "dice_c", "kappa"]].rename(columns={"dice_c": "dice_c_p2", "kappa": "kappa_p2"})
m = m.merge(p2r, on="image", how="inner")
print("\npaired (n=%d): human - detector Dice = %+.3f (median %+.3f)" %
      (len(m), (m.dice_c_h - m.dice_c_p1).mean(), (m.dice_c_h - m.dice_c_p1).median()))
print("             human - heuristic Dice = %+.3f" % (m.dice_c_h - m.dice_c_p2).mean())
print("             human - detector kappa = %+.3f" % (m.kappa_h - m.kappa_p1).mean())

# how often would the detector flag a human box?
tr = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tr = tr[tr.idx < 500]
med = tr[F].median().fillna(0)
y = (tr.kappa < 0.5).astype(int)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), y,
                                                         sample_weight=np.where(y == 1, 6.0, 1.0))
ph = h[F].fillna(med)
s = clf.predict_proba(ph)[:, 1]
t = (h.kappa < 0.5).astype(int).values
print("\n== detector applied to human boxes ==")
print("  flagged at 20%% budget: %d/%d (%.1f%%)" % ((s >= np.quantile(s, 0.8)).sum(), len(s), 80.0))
if t.sum() >= 3:
    print("  AUC on %d severe cases: %.3f" % (t.sum(), roc_auc_score(t, s)))
print("  flagged boxes: mean kappa %.3f, mean Dice %.3f" %
      (h.kappa.values[s >= np.quantile(s, 0.8)].mean(), h.dice_c.values[s >= np.quantile(s, 0.8)].mean()))
print("  unflagged boxes: mean kappa %.3f, mean Dice %.3f" %
      (h.kappa.values[s < np.quantile(s, 0.8)].mean(), h.dice_c.values[s < np.quantile(s, 0.8)].mean()))
print("  correlation flag vs kappa: Spearman %.3f" % pd.Series(s).corr(pd.Series(h.kappa.values), method="spearman"))
