#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Decision-curve analysis for 'ask for a redraw' across box sources."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier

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

sets = {}
p1 = prep(pd.read_csv(os.path.join(OUT, "features_p1.csv")))
p1["dice_p0"] = p1.image.map(p0)
sets["ISIC P1 (detector)"] = p1.dropna(subset=["dice_p0"])

bu = prep(pd.read_csv(os.path.join(OUT, "features_busi.csv")))
sets["BUSI (ultrasound)"] = bu

kv = prep(pd.read_csv(os.path.join(OUT, "features_kvasir.csv")))
sets["Kvasir (endoscopy)"] = kv[kv.tier == "P2"]


def net_benefit(p, t, pt):
    ask = p >= pt
    tp = (ask & t).sum()
    fp = (ask & ~t).sum()
    n = len(t)
    return tp / n - fp / n * (pt / (1 - pt))


fig, axes = plt.subplots(1, len(sets), figsize=(4.2 * len(sets), 3.8))
if len(sets) == 1:
    axes = [axes]
for ax, (tag, d) in zip(axes, sets.items()):
    d = d.copy()
    p = clf.predict_proba(d[F].fillna(med))[:, 1]
    t = (d.kappa < 0.5).values.astype(bool)
    prev = t.mean()
    pts = np.linspace(0.01, 0.9, 90)
    nb_m = [net_benefit(p, t, pt) for pt in pts]
    nb_all = [prev - (1 - prev) * pt / (1 - pt) for pt in pts]
    ax.plot(pts, nb_m, lw=2, label="triage model")
    ax.plot(pts, nb_all, "--", lw=1, label="ask everyone")
    ax.axhline(0, c="k", lw=1, label="ask nobody")
    ax.set_xlabel("threshold probability $p_t$")
    ax.set_ylabel("net benefit")
    ax.set_title("%s\nprevalence %.2f, n=%d" % (tag, prev, len(d)), fontsize=9)
    ax.set_ylim(min(-0.05, min(nb_m) - 0.05), max(prev * 0.9, 0.1))
    ax.legend(fontsize=7)
    ax.grid(alpha=.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_dca.png"), dpi=170)
print("saved fig_dca.png")

print("\n== net benefit at clinically plausible thresholds ==")
for tag, d in sets.items():
    d = d.copy()
    p = clf.predict_proba(d[F].fillna(med))[:, 1]
    t = (d.kappa < 0.5).values.astype(bool)
    prev = t.mean()
    line = "  %-22s prev %.2f |" % (tag, prev)
    for pt in (0.1, 0.2, 0.3, 0.5):
        line += "  NB(%.2f) model %.3f / all %.3f" % (pt, net_benefit(p, t, pt), prev - (1 - prev) * pt / (1 - pt))
    print(line)
