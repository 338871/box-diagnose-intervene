#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""5-fold image-level cross-validation for the gain predictor and the action selector."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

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


f3 = prep(pd.read_csv(f"{OUT}/features3.csv"))
p1 = prep(pd.read_csv(f"{OUT}/features_p1.csv"))
tt = pd.read_csv(f"{OUT}/tighten_train.csv")
tp1 = pd.read_csv(f"{OUT}/tighten_p1.csv")
tight = f3[f3.tier == "P0_tight"].set_index("image").dice_c
hum = set(pd.read_csv(f"{OUT}/features_human.csv").image.unique())

f3["fold"] = (f3.idx // 200).clip(0, 4)
p1["fold"] = (p1.idx // 200).clip(0, 4)
tp1["fold"] = (tp1.image.map(p1.set_index("image").fold)).astype(int)

rows = []
for k in range(5):
    tr = f3[f3.fold != k].copy()
    tr["gain"] = tr.image.map(tight) - tr.dice_c
    tr = tr.dropna(subset=["gain"])
    med = tr[F].median().fillna(0)
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                        random_state=0).fit(tr[F].fillna(med), tr.gain)
    ytr = (tr.kappa < 0.5).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                         random_state=0).fit(tr[F].fillna(med), ytr,
                                                             sample_weight=np.where(ytr == 1, 6.0, 1.0))
    te = p1[p1.fold == k].copy()
    te["gain"] = te.image.map(tight) - te.dice_c
    te = te.dropna(subset=["gain"])
    te["pg"] = reg.predict(te[F].fillna(med))
    te["pd"] = clf.predict_proba(te[F].fillna(med))[:, 1]
    kk = max(1, int(0.2 * len(te)))
    g = te.gain.values
    rows.append(dict(fold=k, n=len(te), pos=int((te.kappa < 0.5).sum()),
                     auc=roc_auc_score((te.kappa < 0.5).astype(int), te.pd),
                     value_gain=g[np.argsort(-te.pg.values)[:kk]].mean(),
                     det_gain=g[np.argsort(-te.pd.values)[:kk]].mean(),
                     det=te[["image", "pd"]]))

d = pd.DataFrame(rows)
print("== 5-fold image-level CV: detector and gain predictor ==")
print(d[["fold", "n", "pos", "auc"]].round(3).to_string(index=False))
print("  AUC %.3f ± %.3f" % (d.auc.mean(), d.auc.std()))
print("  20%% budget, gain per query: value %.3f ± %.3f   detector %.3f ± %.3f" %
      (d.value_gain.mean(), d.value_gain.std(), d.det_gain.mean(), d.det_gain.std()))

# ---- selector, same folds ----
res = []
for k in range(5):
    ttr = f3[f3.fold != k].merge(tt, on=["image", "tier"], how="inner")
    med2 = ttr[F].median().fillna(0)
    models = {}
    for a in ACT:
        y = ttr["dice_" + a] - ttr.dice_base
        ok = y.notna()
        models[a] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                                  random_state=0).fit(ttr.loc[ok, F].fillna(med2), y[ok])
    te = p1[p1.fold == k].merge(tp1, on="image", how="inner")
    base = te.dice_base.values
    cols = [base]; pred = [np.zeros(len(te))]
    for a in ACT:
        v = te["dice_" + a].values.astype(float)
        cols.append(np.where(np.isfinite(v), v, base))
        pred.append(np.where(np.isfinite(v), models[a].predict(te[F].fillna(med2)), -1e9))
    stack = np.vstack(cols); P = np.vstack(pred)
    pick = P.argmax(0)
    real = stack[pick, np.arange(len(te))]
    hh = te.image.isin(hum).values
    res.append(dict(fold=k, base=base.mean(), sel=real.mean(), oracle=stack.max(0).mean(),
                    tight=te.dice_tight.values.mean(),
                    h_base=base[hh].mean() if hh.any() else np.nan,
                    h_sel=real[hh].mean() if hh.any() else np.nan,
                    h_tight=te.dice_tight.values[hh].mean() if hh.any() else np.nan,
                    n_h=int(hh.sum())))

r = pd.DataFrame(res)
print("\n== 5-fold image-level CV: selector over repair actions ==")
print(r.round(3).to_string(index=False))
print("  all images: base %.3f  selector %.3f  oracle %.3f" % (r.base.mean(), r.sel.mean(), r.oracle.mean()))
b, s, t_ = r.h_base.mean(), r.h_sel.mean(), r.h_tight.mean()
print("  human-box images (n=%d per fold): base %.3f  selector %.3f  redraw %.3f  -> %.0f%% of the redraw gain" %
      (r.n_h.mean(), b, s, t_, 100 * (s - b) / (t_ - b)))
