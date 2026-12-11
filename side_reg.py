#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-side expansion regression: can we predict how much to grow each box edge?"""
import os, sys
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, cv2
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from feat4 import make_boxes, load_gt, tight_box, clip_box

OUT = "/root/box_robust/out"
GT = "/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth"
IMGS = "/root/box_robust/data/hf_images"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
BASE = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
        "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
        "iou_score", "ring_sim", "fill"] + JIT


def sides(g, b):
    x0, y0, x1, y1 = b
    ys, xs = np.where(g)
    return [max(0.0, x0 - xs.min()) / 1024, max(0.0, xs.max() - x1) / 1024,
            max(0.0, y0 - ys.min()) / 1024, max(0.0, ys.max() - y1) / 1024]


def build(feat_csv, boxes_csv=None):
    f = pd.read_csv(os.path.join(OUT, feat_csv))
    f["fill"] = (f.pred_area / np.maximum(f.box_area, 1e-6)).clip(0, 20)
    bx = pd.read_csv(os.path.join(OUT, boxes_csv)).set_index("image") if boxes_csv else None
    rows = []
    for name, grp in f.groupby("image", sort=False):
        gp = os.path.join(GT, name + "_segmentation.png")
        if not os.path.exists(gp):
            continue
        g = load_gt(gp)
        if g.sum() < 50:
            continue
        if bx is not None:
            r0 = bx.loc[name]
            if not np.isfinite(r0.x0):
                continue
            im = cv2.imread(os.path.join(IMGS, name + ".jpg"))
            h, w = im.shape[:2]
            b = clip_box(np.array([r0.x0, r0.y0, r0.x1, r0.y1], float) * np.array([1024 / w, 1024 / h, 1024 / w, 1024 / h]))
            for _, r in grp.iterrows():
                d = r.to_dict(); d.update(dict(zip(["l", "r", "t", "b"], sides(g, b)))); rows.append(d)
        else:
            boxes = make_boxes(tight_box(g))
            for _, r in grp.iterrows():
                b = boxes.get(r["tier"])
                if b is None:
                    continue
                d = r.to_dict(); d.update(dict(zip(["l", "r", "t", "b"], sides(g, b)))); rows.append(d)
    return pd.DataFrame(rows)


tr = build("features3.csv")
tr = tr[tr.idx < 500] if "idx" in tr.columns else tr
te = build("features_p1.csv", "p1_boxes.csv")
med = tr[BASE].median()
Xtr, Xte = tr[BASE].fillna(med), te[BASE].fillna(med)
print("train %d  test(P1) %d" % (len(tr), len(te)))
for s in ["l", "r", "t", "b"]:
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                      random_state=0).fit(Xtr, tr[s])
    pr = np.clip(m.predict(Xte), 0, 1)
    base = np.zeros(len(te))
    print("  side %s: MAE %.4f  vs zero %.4f  (mean true %.4f)  gain %.1f%%" %
          (s, mean_absolute_error(te[s], pr), mean_absolute_error(te[s], base), te[s].mean(),
           100 * (1 - mean_absolute_error(te[s], pr) / max(mean_absolute_error(te[s], base), 1e-9))))
print("  P1 boxes needing >2%% expansion: L %.2f R %.2f T %.2f B %.2f" %
      tuple((te[s] > 0.02).mean() for s in ["l", "r", "t", "b"]))
