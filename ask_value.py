#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Value of asking: how much Dice is recovered by querying a redraw on the flagged boxes?"""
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
    d = d.copy()
    d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20)
    return d


f3 = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tr = f3[f3.idx < 500]
med = tr[F].median()
y = (tr.kappa < 0.5).astype(int)
w = np.where(y == 1, 6.0, 1.0)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), y, sample_weight=w)

w2 = pd.read_csv(os.path.join(OUT, "w2.csv"))
p0 = w2[w2.tier == "P0_tight"].set_index("image").dice0
p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
p1["dice_p0"] = p1.image.map(p0)
p1 = p1.dropna(subset=["dice_p0"])
p1["gain"] = np.clip(p1.dice_p0 - p1.dice_c, 0, None)      # value of a perfect redraw
p1["p"] = clf.predict_proba(p1[F].fillna(med))[:, 1]
print("P1 boxes n=%d  mean Dice %.3f  mean Dice after redraw %.3f  total headroom %.3f" %
      (len(p1), p1.dice_c.mean(), p1.dice_p0.mean(), p1.gain.mean()))
print("\nbudget  flagged  mean gain (model)  mean gain (random)  captured share")
rng = np.random.default_rng(0)
for frac in (0.05, 0.10, 0.20, 0.30, 0.50):
    k = int(frac * len(p1))
    top = p1.nlargest(k, "p")
    rnd = p1.sample(k, random_state=0)
    print("  %3d%%   %4d     %.4f            %.4f            %.1f%%" %
          (frac * 100, k, top.gain.mean(), rnd.gain.mean(), 100 * top.gain.sum() / p1.gain.sum()))
print("\nAUC for 'gain > 0.05': %.3f" % roc_auc_score((p1.gain > 0.05).astype(int), p1.p))
print("boxes with gain>0.05: %.2f, their mean gain %.3f" %
      ((p1.gain > 0.05).mean(), p1.loc[p1.gain > 0.05, "gain"].mean()))
