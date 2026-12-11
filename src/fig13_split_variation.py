#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recompute the 20 image-level splits, save them, and plot the distribution."""
import numpy as np, pandas as pd, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

OUT = "/root/box_robust/out"
FIG = os.path.join(OUT, "figs_final")
os.makedirs(FIG, exist_ok=True)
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


f3 = prep(pd.read_csv(f"{OUT}/features3.csv"))
p1 = prep(pd.read_csv(f"{OUT}/features_p1.csv"))
tt = pd.read_csv(f"{OUT}/tighten_train.csv")
tp1 = pd.read_csv(f"{OUT}/tighten_p1.csv")
hum = set(pd.read_csv(f"{OUT}/features_human.csv").image.unique())
imgs = np.array(sorted(f3.image.unique()))
rng = np.random.default_rng(0)


def run(tr_imgs, te_imgs):
    tr = f3[f3.image.isin(tr_imgs)]
    ttr = tr.merge(tt, on=["image", "tier"], how="inner")
    med = ttr[F].median().fillna(0)
    models = {}
    for a in ACT:
        y = ttr["dice_" + a] - ttr.dice_base
        ok = y.notna()
        models[a] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                                  random_state=0).fit(ttr.loc[ok, F].fillna(med), y[ok])
    te = p1[p1.image.isin(te_imgs)].merge(tp1, on="image", how="inner")
    base = te.dice_base.values
    cols = [base]; pred = [np.zeros(len(te))]
    for a in ACT:
        v = te["dice_" + a].values.astype(float)
        cols.append(np.where(np.isfinite(v), v, base))
        pred.append(np.where(np.isfinite(v), models[a].predict(te[F].fillna(med)), -1e9))
    stack = np.vstack(cols); P = np.vstack(pred)
    pick = P.argmax(0)
    real = stack[pick, np.arange(len(te))]
    hh = te.image.isin(hum).values
    b, s, t_ = base[hh].mean(), real[hh].mean(), te.dice_tight.values[hh].mean()
    return dict(n=len(te), n_h=int(hh.sum()), base=base.mean(), sel=real.mean(),
                recovery=100 * (s - b) / (t_ - b))


rows = []
for k in range(20):
    perm = rng.permutation(imgs)
    r = run(set(perm[:500]), set(perm[500:]))
    r["split"] = k + 1
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv(f"{OUT}/split_variation.csv", index=False)
print(d.round(2).to_string(index=False))
print("\nrecovery %.1f ± %.1f  [%.0f, %.0f]" % (d.recovery.mean(), d.recovery.std(), d.recovery.min(), d.recovery.max()))

plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.8, "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "legend.frameon": False})
fig, ax = plt.subplots(figsize=(4.6, 2.8))
vals = np.sort(d.recovery.values)
y = np.arange(1, len(vals) + 1)
ax.hlines(y, 0, vals, color="#b8c4cc", lw=1.0)
ax.plot(vals, y, "o", ms=4.5, color="#00798c", label="20 random image-level splits")
mu, sd = vals.mean(), vals.std()
ax.axvspan(mu - sd, mu + sd, color="#00798c", alpha=0.10, lw=0)
ax.axvline(mu, color="#00798c", lw=1.4, ls="--")
ax.text(mu + 1.5, 1.2, "mean %.0f%% ± %.0f%%" % (mu, sd), color="#00798c", fontsize=7.5)
ax.axvline(100, color="#999999", lw=1.0, ls=":")
ax.text(99, len(vals) * 0.55, "human redraw", rotation=90, va="center", ha="right", fontsize=7, color="#666666")
ax.set_xlim(30, 104)
ax.set_ylim(0.5, len(vals) + 0.8)
ax.set_yticks([])
ax.set_xlabel("recovery of the human-redraw gain (%)")
ax.set_ylabel("splits (sorted)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig13_split_variation.png"), bbox_inches="tight")
print("saved fig13_split_variation.png")
