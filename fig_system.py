#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure 1: system overview (v2, fixed layout)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "/root/box_robust/out/figs_final"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")

C1, C2, C3, C4 = "#e8f1f8", "#e6f2e6", "#fdf0e3", "#f3e8f5"


def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.0",
                                fc=fc, ec="#333333", lw=0.9))
    ax.text(x + w / 2, y + h - 4.0, title, ha="center", va="center", fontsize=8.4, weight="bold")
    n = len(lines)
    if n:
        step = (h - 12) / max(n, 1)
        for i, s in enumerate(lines):
            ax.text(x + w / 2, y + h - 10.0 - i * step, s, ha="center", va="center", fontsize=6.6)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10,
                                 lw=1.0, color="#333333", shrinkA=1, shrinkB=1))


Y, H = 20, 24
box(0.5, Y, 15, H, "Input", ["image", "box  b"], C1)
box(18.5, Y, 18, H, "Geometry", [r"coverage $\kappa$", r"ceiling $D_{\rm oracle}$", r"$2\kappa/(1+\kappa)$"], C2)
box(39.5, Y + 14, 22, H - 8, "Evidence 1", ["21 descriptors of", "box + prediction"], C3)
box(39.5, Y - 6, 22, H - 8, "Evidence 2", ["frozen embedding", "+ box mask"], C3)
box(64.5, Y, 15, H, "Fusion", ["rank average", "AUC 0.985"], C4)
box(82.5, Y, 17, H, "Decision", ["use the mask", "or ask for", "a redrawn box"], C4)

arrow(15.5, Y + H / 2, 18.5, Y + H / 2)
arrow(36.5, Y + H * 0.68, 39.5, Y + 22)
arrow(36.5, Y + H * 0.32, 39.5, Y + 10)
arrow(61.5, Y + 22, 64.5, Y + 20)
arrow(61.5, Y + 10, 64.5, Y + 12)
arrow(79.5, Y + H / 2, 82.5, Y + H / 2)

ax.text(50, 52.5, "Diagnose the prompt before optimising the mask",
        ha="center", va="center", fontsize=10, weight="bold")
ax.text(50, 9.5,
        r"$1-{\rm Dice}_0=(1-D_{\rm oracle})+(D_{\rm oracle}-{\rm Dice}_c)+({\rm Dice}_c-{\rm Dice}_0)$",
        ha="center", va="center", fontsize=8.2)
ax.text(50, 4.0,
        "geometric, irrecoverable          accessible but unattained          leak",
        ha="center", va="center", fontsize=6.8, color="#444444")

fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_system.png"), dpi=300, bbox_inches="tight")
print("saved")
