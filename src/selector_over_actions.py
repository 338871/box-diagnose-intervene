#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Selector over intervention actions, now including automatic tightening."""
import os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import rankdata

OUT = "/root/box_robust/out"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT
ACT = ["sh9", "sh19", "iter1", "p50", "pt"]


def prep(d):
    d = d.copy()
    d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20)
    for c in F:
        if c not in d:
            d[c] = np.nan
    return d


tr = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tt = pd.read_csv(os.path.join(OUT, "tighten_train.csv"))
tr = tr.merge(tt, on=["image", "tier"], how="inner")
tr = tr[tr.idx < 500]
print("train rows", len(tr))

te_f = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
te_t = pd.read_csv(os.path.join(OUT, "tighten_p1.csv"))
te = te_f.merge(te_t, on="image", how="inner")
print("test rows", len(te))

med = tr[F].median().fillna(0)
models = {}
for a in ACT:
    col = "dice_" + a
    y = tr[col] - tr.dice_base
    models[a] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                              random_state=0).fit(tr[F].fillna(med), y)
    rho = np.corrcoef(rankdata(models[a].predict(tr[F].fillna(med))), rankdata(y))[0, 1]
    print("  trained %-6s target mean %+.3f  (rank corr on train %.2f)" % (a, y.mean(), rho))

print("\n== P1: fixed actions ==")
print("  use the box        %.3f" % te.dice_base.mean())
for a in ACT:
    print("  %-18s %.3f" % ("auto: " + a, te["dice_" + a].mean()))
print("  human redraw       %.3f" % te.dice_tight.mean())

P = {a: models[a].predict(te[F].fillna(med)) for a in ACT}
base = te.dice_base.values
stack = np.vstack([base] + [te["dice_" + a].values for a in ACT])
true_gain = stack - base
pred_gain = np.vstack([np.zeros(len(te))] + [P[a] for a in ACT])
pick = pred_gain.argmax(0)
realised = stack[pick, np.arange(len(te))]
oracle = stack.max(0)
print("\n== selector ==")
print("  predicted-action Dice %.3f" % realised.mean())
print("  oracle over actions   %.3f" % oracle.mean())
print("  share choosing tighten %.2f  point %.2f  use %.2f" %
      (((pick >= 1) & (pick <= 4)).mean(), (pick == 5).mean(), (pick == 0).mean()))
print("  fraction where selector >= redraw - 0.02: %.2f" % ((realised >= te.dice_tight.values - 0.02).mean()))

for c in (0.0, 0.05, 0.10):
    net = pred_gain.copy()
    net[1:5] -= c * 0.2   # automatic tightening is cheap
    net[5] -= c           # a point costs one click
    k = net.argmax(0)
    v = stack[k, np.arange(len(te))]
    print("  cost %.2f: mean Dice %.3f  (tighten %.2f, point %.2f, use %.2f)" %
          (c, v.mean(), ((k >= 1) & (k <= 4)).mean(), (k == 5).mean(), (k == 0).mean()))
