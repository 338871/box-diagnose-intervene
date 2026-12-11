#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Are the gain regressor, the detector and the selector leak-free? Re-evaluate on unseen images only."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata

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


f3 = prep(pd.read_csv(f"{OUT}/features3.csv"))
p1 = prep(pd.read_csv(f"{OUT}/features_p1.csv"))
tight = f3[f3.tier == "P0_tight"].set_index("image").dice_c

tr = f3[f3.idx < 500].copy()
tr["gain"] = tr.image.map(tight) - tr.dice_c
tr = tr.dropna(subset=["gain"])
med = tr[F].median().fillna(0)

reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                    random_state=0).fit(tr[F].fillna(med), tr.gain)
ytr = (tr.kappa < 0.5).astype(int)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), ytr,
                                                         sample_weight=np.where(ytr == 1, 6.0, 1.0))

te = p1.copy()
te["gain"] = te.image.map(tight) - te.dice_c
te = te.dropna(subset=["gain"])
te["pg"] = reg.predict(te[F].fillna(med))
te["pd"] = clf.predict_proba(te[F].fillna(med))[:, 1]

SEM = {"all 1000 images": te, "images 501-1000 (unseen)": te[te.idx >= 500]}
for name, sub in SEM.items():
    y = (sub.kappa < 0.5).astype(int).values
    g = sub.gain.values
    print(f"\n== {name}: n={len(sub)}, positives={y.sum()} ==")
    print("  detector AUC %.3f  PR-AUC %.3f  prevalence %.3f" % (roc_auc_score(y, sub.pd.values),
                                                                 average_precision_score(y, sub.pd.values), y.mean()))
    for budget in (0.10, 0.20, 0.30):
        k = max(1, int(budget * len(sub)))
        idx_d = np.argsort(-sub.pd.values)[:k]
        tp = y[idx_d].sum(); fp = k - tp
        prec = tp / k; rec = tp / max(y.sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        sel_g = np.argsort(-sub.pg.values)[:k]
        rng = np.random.default_rng(0)
        rnd = np.mean([g[rng.choice(len(g), k, replace=False)].mean() for _ in range(50)])
        print("  budget %.0f%%: recall %.2f precision %.2f F1 %.2f | gain per query: value %.3f  detector %.3f  random %.3f  oracle %.3f" %
              (100 * budget, rec, prec, f1, g[sel_g].mean(), g[idx_d].mean(), rnd, np.sort(g)[::-1][:k].mean()))

# ---- selector over repair actions ----
tt = pd.read_csv(f"{OUT}/tighten_train.csv")
ttr = f3[f3.idx < 500].merge(tt, on=["image", "tier"], how="inner")
tp1 = pd.read_csv(f"{OUT}/tighten_p1.csv")
tte = p1.merge(tp1, on="image", how="inner")
ACT = ["sh9", "sh19", "iter1", "p50", "pt"]
med2 = ttr[F].median().fillna(0)
models = {}
for a in ACT:
    y = ttr["dice_" + a] - ttr.dice_base
    ok = y.notna()
    models[a] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                              random_state=0).fit(ttr.loc[ok, F].fillna(med2), y[ok])

base = tte.dice_base.values
cols = [base]; pred = [np.zeros(len(tte))]
for a in ACT:
    v = tte["dice_" + a].values.astype(float)
    cols.append(np.where(np.isfinite(v), v, base))
    pred.append(np.where(np.isfinite(v), models[a].predict(tte[F].fillna(med2)), -1e9))
stack = np.vstack(cols); P = np.vstack(pred)
pick = P.argmax(0)
real = stack[pick, np.arange(len(tte))]
h = set(pd.read_csv(f"{OUT}/features_human.csv").image.unique())

for name, m in [("all 1000 images", np.ones(len(tte), bool)), ("images 501-1000 (unseen)", (tte.idx >= 500).values)]:
    print("\n== selector, %s ==" % name)
    print("  mean Dice: base %.3f  selector %.3f  oracle-over-actions %.3f" % (base[m].mean(), real[m].mean(), stack[:, m].max(0).mean()))
    ok = m & np.isin(tte.image.values, list(h))
    if ok.sum() > 10:
        b, s, t_ = base[ok].mean(), real[ok].mean(), tte.dice_tight.values[ok].mean()
        print("  human subset n=%d: base %.3f  selector %.3f  redraw %.3f  -> %.0f%% of the redraw gain" %
              (ok.sum(), b, s, t_, 100 * (s - b) / (t_ - b)))
    print("  action mix:", pd.Series([(["use"] + ACT)[i] for i in pick[m]]).value_counts(normalize=True).round(2).to_dict())
