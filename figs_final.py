#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate publication figures (300 dpi) for the CMPB submission."""
import os, sys, glob
sys.path.insert(0, "/root/box_robust/code")
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_curve, auc
from scipy.stats import rankdata
from feat4 import load_gt

OUT = "/root/box_robust/out"
FIG = os.path.join(OUT, "figs_final")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.8, "figure.dpi": 300,
                     "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.4, "legend.frameon": False})

JIT = ["jit_iou", "jit_min", "area_cv", "outside_disp"]
F = ["box_area", "box_aspect", "box_cx", "box_cy", "edge", "in_mean", "in_std", "ring_mean",
     "contrast", "pred_area", "pred_in_box", "border_touch", "prob_mean", "prob_max",
     "iou_score", "ring_sim", "fill"] + JIT


def prep(d):
    d = d.copy(); d["fill"] = (d.pred_area / np.maximum(d.box_area, 1e-6)).clip(0, 20); return d


# ---------------- load ----------------
w2 = pd.read_csv(os.path.join(OUT, "w2.csv"))
w2["mu"] = pd.to_numeric(w2["mu"], errors="coerce")
p2 = pd.read_csv(os.path.join(OUT, "p2.csv")); p2 = p2[p2.get("ok", 1) == 1] if "ok" in p2.columns else p2
f3 = prep(pd.read_csv(os.path.join(OUT, "features3.csv")))
tr = f3[f3.idx < 500]
med = tr[F].median()
ytr = (tr.kappa < 0.5).astype(int)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                     random_state=0).fit(tr[F].fillna(med), ytr,
                                                         sample_weight=np.where(ytr == 1, 6.0, 1.0))

# P1 IoU vs kappa
bx = pd.read_csv(os.path.join(OUT, "p1_boxes.csv"))
f1 = pd.read_csv(os.path.join(OUT, "features_p1.csv")).set_index("image")
rows = []
for _, r in bx.iterrows():
    n = r["image"]; gp = f"/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth/{n}_segmentation.png"
    if not os.path.exists(gp) or n not in f1.index:
        continue
    g = load_gt(gp); ys, xs = np.where(g)
    gt = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
    b = [r.x0, r.y0, r.x1, r.y1]
    ix = max(0, min(b[2], gt[2]) - max(b[0], gt[0])); iy = max(0, min(b[3], gt[3]) - max(b[1], gt[1]))
    inter = ix * iy; a = (b[2] - b[0]) * (b[3] - b[1]); ag = (gt[2] - gt[0]) * (gt[3] - gt[1])
    rows.append((inter / (a + ag - inter + 1e-9), f1.loc[n, "kappa"]))
p1iou = pd.DataFrame(rows, columns=["iou", "kappa"])

# ---------------- Fig 1: IoU vs coverage ----------------
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
ax[0].scatter(p1iou.iou, p1iou.kappa, s=3, alpha=.35, c="#00798c", linewidths=0)
ax[0].set_xlabel("IoU(box, reference box)"); ax[0].set_ylabel(r"coverage $\kappa$")
ax[0].set_title("(a) detector boxes (P1)", fontsize=9)
ax[1].scatter(p2.iou_box, p2.kappa, s=3, alpha=.35, c="#d1495b", linewidths=0)
ax[1].set_xlabel("IoU(box, reference box)"); ax[1].set_ylabel(r"coverage $\kappa$")
ax[1].set_title("(b) heuristic boxes (P2)", fontsize=9)
for a in ax:
    a.set_xlim(0, 1); a.set_ylim(0, 1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_iou_kappa.png"), bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 2: lambda and mu ----------------
TIERS = ["P0_tight", "S60", "S80", "L120", "L150", "L200", "D10", "D20", "J50"]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
ax[0].boxplot([w2[w2.tier == t].lam.values * 100 for t in TIERS], positions=range(len(TIERS)), showfliers=False)
ax[0].set_xticks(range(len(TIERS))); ax[0].set_xticklabels(TIERS, rotation=45, fontsize=6)
ax[0].set_ylabel(r"leak rate $\lambda$ (%)")
ax[0].set_title("(a) prediction outside the box", fontsize=9)
ax[1].boxplot([w2[(w2.tier == t) & (w2.n_out > 0)].mu.dropna().values * 100 for t in TIERS],
              positions=range(len(TIERS)), showfliers=False)
ax[1].set_xticks(range(len(TIERS))); ax[1].set_xticklabels(TIERS, rotation=45, fontsize=6)
ax[1].set_ylabel(r"recovery $\mu$ (%)")
ax[1].set_title("(b) truncated lesion recovered", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_lambda_mu.png"), bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 3: ROC ----------------
fig, ax = plt.subplots(figsize=(3.4, 3.1))
for tag, d, c in [("ISIC P1 (detector)", prep(pd.read_csv(os.path.join(OUT, "features_p1.csv"))), "#00798c"),
                  ("Kvasir (endoscopy)", prep(pd.read_csv(os.path.join(OUT, "features_kvasir.csv"))).query("tier=='P2'"), "#6a994e"),
                  ("BUSI (ultrasound)", prep(pd.read_csv(os.path.join(OUT, "features_busi.csv"))), "#bc6c25")]:
    p = clf.predict_proba(d[F].fillna(med))[:, 1]
    t = (d.kappa < 0.5).astype(int).values
    fpr, tpr, _ = roc_curve(t, p)
    ax.plot(fpr, tpr, lw=1.6, c=c, label="%s (%.3f)" % (tag, auc(fpr, tpr)))
ax.plot([0, 1], [0, 1], "k--", lw=.6)
ax.set_xlabel("false alarm rate"); ax.set_ylabel(r"recall ($\kappa<0.5$)")
ax.legend(fontsize=6, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_roc.png"), bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 4: decision curves ----------------
w2p0 = w2[w2.tier == "P0_tight"].set_index("image").dice0
sets = {"detector (P1)": prep(pd.read_csv(os.path.join(OUT, "features_p1.csv"))),
        "ultrasound (BUSI)": prep(pd.read_csv(os.path.join(OUT, "features_busi.csv"))),
        "endoscopy (Kvasir)": prep(pd.read_csv(os.path.join(OUT, "features_kvasir.csv"))).query("tier=='P2'")}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
for axx, (tag, d) in zip(axes, sets.items()):
    p = clf.predict_proba(d[F].fillna(med))[:, 1]
    t = (d.kappa < 0.5).values.astype(bool)
    prev = t.mean()
    pts = np.linspace(0.01, 0.9, 80)
    nb = [(p >= pt)[t].sum() / len(t) - (p >= pt)[~t].sum() / len(t) * pt / (1 - pt) for pt in pts]
    nb_all = [prev - (1 - prev) * pt / (1 - pt) for pt in pts]
    axx.plot(pts, nb, lw=1.6, c="#00798c", label="model")
    axx.plot(pts, nb_all, "--", lw=1, c="#bc6c25", label="ask all")
    axx.axhline(0, c="k", lw=.8)
    axx.set_title(tag, fontsize=8)
    axx.set_xlabel("threshold $p_t$", fontsize=7)
    axx.set_ylim(-0.1, max(0.1, prev * 1.05))
    if tag == "detector (P1)":
        axx.set_ylabel("net benefit")
    axx.legend(fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_dca.png"), bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 5: observed vs ceiling ----------------
fig, ax = plt.subplots(figsize=(3.4, 3.0))
d = w2.sample(min(len(w2), 6000), random_state=0)
sc = ax.scatter(d.D_oracle, d.dice_c, c=d.kappa, s=3, alpha=.5, cmap="viridis", linewidths=0)
ax.plot([0, 1], [0, 1], "r--", lw=.8)
ax.set_xlabel(r"$D_{oracle}=2\kappa/(1+\kappa)$"); ax.set_ylabel("Dice (box-constrained)")
cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label(r"$\kappa$")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_ceiling.png"), bbox_inches="tight"); plt.close(fig)

print("figures written to", FIG)
for f in sorted(glob.glob(os.path.join(FIG, "*.png"))):
    print(" ", os.path.basename(f), os.path.getsize(f) // 1024, "KB")
