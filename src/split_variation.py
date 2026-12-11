#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Seed-1 40-split run: save per-image results, compare estimators, redraw the figure."""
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
rng = np.random.default_rng(1)
N = 40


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
    out = pd.DataFrame(dict(image=te.image.values, base=base, sel=real, tight=te.dice_tight.values))[hh]
    return out


rows, per = [], []
for k in range(N):
    perm = rng.permutation(imgs)
    r = run(set(perm[:500]), set(perm[500:]))
    r["split"] = k + 1
    per.append(r)
    b, s, t_ = r.base.mean(), r.sel.mean(), r.tight.mean()
    head = t_ - b
    gain = s - b
    # per-image ratio, only where the redraw headroom is non-trivial
    ok = (r.tight - r.base) > 0.05
    per_img = ((r.sel - r.base)[ok] / (r.tight - r.base)[ok]).mean() if ok.any() else np.nan
    rows.append(dict(split=k + 1, n_h=len(r), base=b, sel=s, tight=t_, headroom=head, gain=gain,
                     recovery=100 * gain / head, rec_per_image=100 * per_img,
                     rec_med_head=np.nan))
d = pd.DataFrame(rows)
pd.concat(per).to_csv(f"{OUT}/split_per_image.csv", index=False)
d.to_csv(f"{OUT}/split_variation_seed1.csv", index=False)

print(d[["split", "n_h", "base", "sel", "headroom", "gain", "recovery", "rec_per_image"]].round(3).to_string(index=False))
print("\nratio of means : %.1f ± %.1f  [%.1f, %.1f]" % (d.recovery.mean(), d.recovery.std(), d.recovery.min(), d.recovery.max()))
print("per-image ratio: %.1f ± %.1f  [%.1f, %.1f]" % (d.rec_per_image.mean(), d.rec_per_image.std(), d.rec_per_image.min(), d.rec_per_image.max()))
print("median of split recoveries: %.1f" % d.recovery.median())
print("corr(recovery, headroom) = %.3f ; corr(recovery, gain) = %.3f" %
      (np.corrcoef(d.recovery, d.headroom)[0, 1], np.corrcoef(d.recovery, d.gain)[0, 1]))
print("absolute gain: %.4f ± %.4f  [%.3f, %.3f]" % (d.gain.mean(), d.gain.std(), d.gain.min(), d.gain.max()))

plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.8, "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "legend.frameon": False})
fig, ax = plt.subplots(figsize=(4.6, 3.0))
vals = np.sort(d.recovery.values)
y = np.arange(1, len(vals) + 1)
ax.hlines(y, 30, vals, color="#d5dee3", lw=1.0)
ax.plot(vals, y, "o", ms=4.2, color="#00798c", label="40 random image-level splits")
mu, sd = vals.mean(), vals.std()
ax.axvspan(mu - sd, mu + sd, color="#00798c", alpha=0.10, lw=0)
ax.axvline(mu, color="#00798c", lw=1.4, ls="--")
ax.text(mu + 1.5, 1.2, "mean %.0f%% ± %.0f%%" % (mu, sd), color="#00798c", fontsize=7.5)
ax.axvline(100, color="#999999", lw=1.0, ls=":")
ax.text(99, len(vals) * 0.55, "human redraw", rotation=90, va="center", ha="right", fontsize=7, color="#666666")
ax.set_xlim(30, 104)
ax.set_ylim(0.5, len(vals) + 1.0)
ax.set_yticks([])
ax.set_xlabel("recovery of the human-redraw gain (%)")
ax.set_ylabel("splits (sorted)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig13_split_variation.png"), bbox_inches="tight")
print("saved fig13 (seed 1)")
