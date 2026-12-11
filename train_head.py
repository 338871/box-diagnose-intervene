#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostic head: handcrafted features vs +pooled-embedding features."""
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

OUT = "/root/box_robust/out"
JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
BASE = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
        "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
        "iou_score", "ring_sim", "fill"] + JIT


def prep_feats(d):
    d = d.copy()
    d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20)
    return d


def load_emb(path):
    z = np.load(path, allow_pickle=True)
    df = pd.DataFrame({"image": z["image"], "tier": z["tier"], "cos": z["cos"],
                       "kappa_e": z["kappa"], "dice_e": z["dice_c"]})
    return df, z["vb"], z["vr"]


def main():
    # ---- ISIC training table ----
    f3 = prep_feats(pd.read_csv(os.path.join(OUT, "features3.csv")))
    emb, vb, vr = load_emb(os.path.join(OUT, "emb_isic.npz"))
    emb["_i"] = np.arange(len(emb))
    df = f3.merge(emb, on=["image", "tier"], how="inner")
    order = df["_i"].values
    VB, VR = vb[order], vr[order]
    print("ISIC merged rows", len(df))

    tr = df.idx < 500
    te = df.idx >= 600
    y = (df.kappa < 0.5).astype(int).values
    Xb = df[BASE].fillna(df[BASE].median())

    pca = PCA(n_components=64, random_state=0).fit((VB[tr.values] - VR[tr.values]))
    Z = pca.transform(VB - VR).astype(np.float32)
    Xe = np.hstack([Xb.values, Z, df[["cos"]].values])

    clf_b = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                           random_state=0).fit(Xb[tr], y[tr])
    clf_e = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                           random_state=0).fit(Xe[tr.values], y[tr])
    print("\n== ISIC held-out (idx>=600) ==")
    print("  base 21          AUC %.3f" % roc_auc_score(y[te], clf_b.predict_proba(Xb[te])[:, 1]))
    print("  base + emb(PCA)  AUC %.3f" % roc_auc_score(y[te], clf_e.predict_proba(Xe[te.values])[:, 1]))
    print("  explained var    %.3f" % pca.explained_variance_ratio_.sum())

    # ---- cross-source / cross-dataset ----
    def external(feat_csv, emb_npz, tag, target="kappa<0.5"):
        f = prep_feats(pd.read_csv(os.path.join(OUT, feat_csv)))
        e, vb2, vr2 = load_emb(os.path.join(OUT, emb_npz))
        e["_i"] = np.arange(len(e))
        # align on image (+tier when present)
        key = ["image", "tier"] if "tier" in f.columns and set(f.tier) & set(e.tier) else ["image"]
        if key == ["image"]:
            f = f.drop_duplicates("image")
            e = e.drop_duplicates("image")
        d = f.merge(e, on=key, how="inner")
        if len(d) == 0:
            print("  %-10s no overlap" % tag); return
        o = d["_i"].values
        vbe, vre = vb2[o], vr2[o]
        ye = (d.kappa < 0.5).astype(int).values
        xb = d[BASE].fillna(d[BASE].median())
        ze = pca.transform(vbe - vre).astype(np.float32)
        xe = np.hstack([xb.values, ze, d[["cos"]].values])
        ab = roc_auc_score(ye, clf_b.predict_proba(xb)[:, 1])
        ae = roc_auc_score(ye, clf_e.predict_proba(xe)[:, 1])
        print("  %-10s n=%4d pos=%4d  base %.3f  base+emb %.3f" % (tag, len(d), ye.sum(), ab, ae))

    print("\n== external sources (trained on ISIC only) ==")
    external("features_p1.csv", "emb_p1.npz", "ISIC P1")
    external("features_busi.csv", "emb_busi.npz", "BUSI")


if __name__ == "__main__":
    main()
