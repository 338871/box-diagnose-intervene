#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Predicting the value of asking: from a box to the Dice a redraw would recover."""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from scipy.stats import spearmanr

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


f3 = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tight = f3[f3.tier == "P0_tight"].set_index("image").dice_c
f3 = f3[f3.idx < 500].copy()
f3["gain"] = f3.image.map(tight) - f3.dice_c
tr = f3.dropna(subset=["gain"])

p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
p1["gain"] = p1.image.map(tight) - p1.dice_c
te = p1.dropna(subset=["gain"])

med = tr[F].median().fillna(0)
reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=20,
                                    random_state=0).fit(tr[F].fillna(med), tr.gain)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                    random_state=0).fit(tr[F].fillna(med), (tr.kappa < 0.5).astype(int),
                                                        sample_weight=np.where(tr.kappa < 0.5, 6.0, 1.0))

def show(tag, d, score, gtp):
    rho = spearmanr(score, gtp).correlation
    print("  %-22s Spearman(pred, true gain) %.3f   mean pred %.3f  mean true %.3f" %
          (tag, rho, score.mean(), gtp.mean()))

te = te.copy()
te["pred_gain"] = reg.predict(te[F].fillna(med))
te["det"] = clf.predict_proba(te[F].fillna(med))[:, 1]
print("== prediction quality (P1) ==")
show("value predictor", te, te.pred_gain.values, te.gain.values)
show("truncation detector", te, te.det.values, te.gain.values)
print("  R2 of gain predictor: %.3f" % (1 - ((te.pred_gain - te.gain) ** 2).sum() /
                                         ((te.gain - te.gain.mean()) ** 2).sum()))

print("\n== asking policy: realised gain per queried box ==")
rng = np.random.default_rng(0)
for frac in (0.05, 0.10, 0.20, 0.30):
    k = int(frac * len(te))
    sel_v = np.argsort(-te.pred_gain.values)[:k]
    sel_d = np.argsort(-te.det.values)[:k]
    sel_o = np.argsort(-te.gain.values)[:k]
    sel_r = rng.choice(len(te), k, replace=False)
    print("  budget %3d%%  value %.3f | detector %.3f | oracle %.3f | random %.3f" %
          (frac * 100, te.gain.values[sel_v].mean(), te.gain.values[sel_d].mean(),
           te.gain.values[sel_o].mean(), te.gain.values[sel_r].mean()))

print("\n== cost-aware rule: ask when predicted gain exceeds a cost c ==")
for c in (0.0, 0.05, 0.10, 0.20):
    ask = te.pred_gain.values > c
    realised = te.gain.values[ask] - c
    print("  c=%.2f  asked %3d/%d (%.0f%%)  net gain per box %.3f  total %.1f" %
          (c, ask.sum(), len(te), 100 * ask.mean(), np.clip(realised, 0, None).mean() if ask.sum() else 0,
           np.clip(realised, 0, None).sum()))

np.save(os.path.join(OUT, "iv_p1.npy"), np.vstack([te.pred_gain, te.det, te.gain]))
print("\nsaved iv_p1.npy")
