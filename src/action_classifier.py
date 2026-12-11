#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Can a direct action classifier beat regress-then-argmax? Evaluate on 10 image-level splits."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

OUT = "/root/box_robust/out"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT
ACT = ["sh9", "sh19", "iter1", "p50", "pt"]
COLS = ["use", "sh9", "sh19", "iter1", "p50", "pt"]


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

res = []
for k in range(10):
    perm = rng.permutation(imgs)
    tr_i, te_i = set(perm[:500]), set(perm[500:])
    ttr = f3[f3.image.isin(tr_i)].merge(tt, on=["image", "tier"], how="inner")
    med = ttr[F].fillna(0)
    # labels: best action per training row
    mat = ttr[["dice_base"] + ["dice_" + a for a in ACT]].copy()
    mat.columns = COLS
    best = mat.idxmax(axis=1)
    # regression baseline
    models = {}
    for a in ACT:
        y = ttr["dice_" + a] - ttr.dice_base
        ok = y.notna()
        models[a] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                                  random_state=0).fit(ttr.loc[ok, F].fillna(med), y[ok])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                         random_state=0).fit(ttr[F].fillna(med), best)

    te = p1[p1.image.isin(te_i)].merge(tp1, on="image", how="inner")
    base = te.dice_base.values
    true = {"use": base}
    for a in ACT:
        v = te["dice_" + a].values.astype(float)
        true[a] = np.where(np.isfinite(v), v, base)
    stack = np.vstack([true[c] for c in COLS])

    # regression argmax
    pred = [np.zeros(len(te))]
    for a in ACT:
        v = te["dice_" + a].values.astype(float)
        pred.append(np.where(np.isfinite(v), models[a].predict(te[F].fillna(med)), -1e9))
    Pr = np.vstack(pred)
    pick_r = Pr.argmax(0)
    # classifier argmax
    Pc = clf.predict_proba(te[F].fillna(med))
    pick_c = Pc.argmax(1)

    hh = te.image.isin(hum).values
    for tag, pick in [("regression", pick_r), ("classifier", pick_c)]:
        real = stack[pick, np.arange(len(te))]
        b, s, t_ = base[hh].mean(), real[hh].mean(), te.dice_tight.values[hh].mean()
        res.append(dict(split=k + 1, method=tag, all_dice=real.mean(),
                        h_base=b, h_sel=s, h_tight=t_, rec=100 * (s - b) / (t_ - b)))
    print("split %2d done" % (k + 1), flush=True)

d = pd.DataFrame(res)
print(d.groupby("method").agg(all_dice=("all_dice", "mean"), h_sel=("h_sel", "mean"),
                               rec=("rec", "mean"), rec_sd=("rec", "std")).round(3).to_string())
