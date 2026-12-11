#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Triage v3: cost-sensitive truncation classifier + kappa/dice regressors."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, roc_auc_score

OUT = "/root/box_robust/out"
df = pd.read_csv(os.path.join(OUT, "features3.csv"))
df["fill"] = (df.pred_area / np.maximum(df.box_area, 1e-6)).clip(0, 20)
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
FEATS = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std",
         "ring_mean", "contrast", "pred_area", "pred_in_box", "border_touch",
         "prob_mean", "prob_max", "iou_score", "ring_sim", "fill"] + JIT
df[FEATS] = df[FEATS].fillna(df[FEATS].median())
df["trunc"] = (df.kappa < 0.95).astype(int)

tr = df[df.idx < 500]
va = df[(df.idx >= 500) & (df.idx < 600)]
te = df[(df.idx >= 600) & (df.tier == "P2")]
te_syn = df[(df.idx >= 600) & (df.tier != "P2")]
print("train %d (trunc %.2f)  val %d  test-P2 %d (trunc %.2f)" %
      (len(tr), tr.trunc.mean(), len(va), len(te), te.trunc.mean()))

w = np.where(tr.trunc == 1, 6.0, 1.0)
clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, min_samples_leaf=20,
                                     l2_regularization=1.0, random_state=0).fit(tr[FEATS], tr.trunc, sample_weight=w)
mk = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=20,
                                   l2_regularization=1.0, random_state=0).fit(tr[FEATS], tr.kappa)
md = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, min_samples_leaf=20,
                                   l2_regularization=1.0, random_state=0).fit(tr[FEATS], tr.dice_c)

def score(d):
    p = clf.predict_proba(d[FEATS])[:, 1]
    k = np.clip(mk.predict(d[FEATS]), 0, 1)
    dc = np.clip(md.predict(d[FEATS]), 0, 1)
    return p, k, dc

# tune threshold on val: smallest t with miss rate <= 0.10
pv, kv, dv = score(va)
tvt = va.trunc.values == 1
best = None
for t in np.arange(0.05, 0.96, 0.01):
    miss = ((pv < t) & tvt).sum() / max(tvt.sum(), 1)
    fa = ((pv >= t) & ~tvt).sum() / max((~tvt).sum(), 1)
    if miss <= 0.10:
        best = (t, miss, fa)
        break
if best is None:
    best = (0.5, 1.0, 0.0)
tstar, miss_v, fa_v = best
print("threshold tuned on val: t*=%.2f  val miss %.3f  val FA %.3f" % (tstar, miss_v, fa_v))

def report(d, tag):
    p, k, dc = score(d)
    tvt = d.trunc.values == 1
    aur = roc_auc_score(tvt, p) if tvt.sum() and (~tvt).sum() else np.nan
    rho = pd.Series(k).corr(pd.Series(d.kappa.values), method="spearman")
    red = p >= tstar
    miss = ((~red) & tvt).sum() / max(tvt.sum(), 1)
    fa = (red & ~tvt).sum() / max((~tvt).sum(), 1)
    Dor_p = 2 * k / (1 + k)
    use = (~red) & (dc / np.maximum(Dor_p, 1e-6) >= 0.80)
    unsafe = (use & tvt).sum() / max(tvt.sum(), 1)
    nb = (red & tvt).sum() / max(tvt.sum(), 1) * tvt.mean() - fa * tvt.mean() * 0.25
    print("\n== %s n=%d ==\n  AUC(trunc) %.3f  Spearman(kappa) %.3f  MAE %.3f" % (tag, len(d), aur, rho, mean_absolute_error(d.kappa, k)))
    print("  redraw rate %.2f  miss(trunc) %.3f  false-alarm %.3f  unsafe-use %.3f" % (red.mean(), miss, fa, unsafe))
    print("  NB(redraw, c=0.2) %.3f" % nb)
    return p, k, dc

report(te_syn, "synthetic held-out")
p2, k2, d2 = report(te, "real P2 held-out")

# ablations on P2
def quick(feats, model="clf"):
    m = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(tr[feats], tr.trunc,
                                                                        sample_weight=w) if model == "clf" else \
        HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(tr[feats], tr.kappa)
    if model == "clf":
        return roc_auc_score(te.trunc, m.predict_proba(te[feats])[:, 1])
    return pd.Series(m.predict(te[feats])).corr(pd.Series(te.kappa.values), method="spearman")

print("\n== ablation (P2) ==")
print("  full feats        AUC %.3f  rho %.3f" % (quick(FEATS), quick(FEATS, "reg")))
print("  no jitter feats   AUC %.3f  rho %.3f" % (quick([f for f in FEATS if f not in JIT]), quick([f for f in FEATS if f not in JIT], "reg")))
print("  box_area only     AUC %.3f  rho %.3f" % (quick(["box_area"]), quick(["box_area"], "reg")))
print("  iou_score only    AUC %.3f  rho %.3f" % (quick(["iou_score"]), quick(["iou_score"], "reg")))

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(te.kappa, k2, s=8, alpha=.5, c=np.where(p2 >= tstar, "crimson", "steelblue"))
ax[0].plot([0, 1], [0, 1], "k--", lw=1)
ax[0].set_xlabel(r"true $\kappa$"); ax[0].set_ylabel(r"$\hat\kappa$")
ax[0].set_title("P2 held-out (red = flagged redraw)")
ax[0].grid(alpha=.25)
ax[1].hist(p2[te.trunc.values == 1], bins=20, alpha=.6, label="truncated")
ax[1].hist(p2[te.trunc.values == 0], bins=20, alpha=.6, label="ok")
ax[1].axvline(tstar, c="k", ls="--")
ax[1].set_xlabel("P(truncated)"); ax[1].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_triage3.png"), dpi=170)
print("saved fig_triage3.png")
