#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Regenerate Fig. 7 (ROC) and Fig. 8 (ceiling) at print resolution."""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_curve, auc

OUT = "/root/box_robust/out"
FIG = os.path.join(OUT, "figs_final")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.8, "figure.dpi": 300,
                     "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.4, "legend.frameon": False})

JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT


def prep(d):
    d = d.copy(); d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20); return d


tr = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tr = tr[tr.idx < 500]
med = tr[F].median()
y = (tr.kappa < 0.5).astype(int)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), y,
                                                         sample_weight=np.where(y == 1, 6.0, 1.0))

sets = [("ISIC detector (P1)", prep(pd.read_csv(os.path.join(OUT, "features_p1.csv"))), "#00798c"),
        ("ISIC heuristic (P2)", prep(pd.read_csv(os.path.join(OUT, "features_p2.csv"))), "#d1495b"),
        ("Kvasir (endoscopy)", prep(pd.read_csv(os.path.join(OUT, "features_kvasir.csv"))).query("tier=='P2'"), "#6a994e"),
        ("BUSI (ultrasound)", prep(pd.read_csv(os.path.join(OUT, "features_busi.csv"))), "#bc6c25")]

fig, ax = plt.subplots(figsize=(7.0, 5.0))
vals = {}
for tag, d, c in sets:
    p = clf.predict_proba(d[F].fillna(med))[:, 1]
    t = (d.kappa < 0.5).astype(int).values
    fpr, tpr, _ = roc_curve(t, p)
    a = auc(fpr, tpr)
    vals[tag] = (a, len(d), int(t.sum()))
    ax.plot(fpr, tpr, lw=1.8, c=c, label="%s  AUC %.3f  (n=%d)" % (tag, a, len(d)))
ax.plot([0, 1], [0, 1], "k--", lw=.7)
ax.set_xlabel("false alarm rate")
ax.set_ylabel("recall ($\\kappa < 0.5$)")
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig7_roc.png"), bbox_inches="tight")
plt.close(fig)

for k, v in vals.items():
    print("%-22s AUC %.4f  n=%d  pos=%d" % (k, v[0], v[1], v[2]))

# ---- ceiling figure ----
w2 = pd.read_csv(os.path.join(OUT, "w2.csv"))
fig, ax = plt.subplots(figsize=(7.0, 5.0))
d = w2.sample(min(len(w2), 6000), random_state=0)
sc = ax.scatter(d.D_oracle, d.dice_c, c=d.kappa, s=4, alpha=.55, cmap="viridis", linewidths=0)
ax.plot([0, 1], [0, 1], "r--", lw=.9)
ax.set_xlabel(r"$D_{\rm oracle}=2\kappa/(1+\kappa)$")
ax.set_ylabel("Dice (box-constrained)")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label(r"$\kappa$")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig8_ceiling.png"), bbox_inches="tight")
print("saved fig7, fig8")
