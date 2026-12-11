# -*- coding: utf-8 -*-
"""Image-level bootstrap for the geometric quantities, and the geometric share of the loss per source."""
import numpy as np, pandas as pd

B = "server_backup/out_20251202"
rng = np.random.default_rng(0)


def stats_block(df, label, B=2000):
    img = df.image.values
    uniq = np.unique(img)
    groups = {g: np.flatnonzero(img == g) for g in uniq}
    d = df.copy()
    d["eff"] = np.where(d.D_oracle > 0, d.dice_c / d.D_oracle, np.nan)
    d["mu"] = d.mu if "mu" in d else np.nan

    def point(x):
        return dict(
            kappa=float(x.kappa.median()),
            dice=float(x.dice_c.mean()),
            lam=float(x.lam.mean()) if "lam" in x else np.nan,
            mu=float(x.mu.mean()) if "mu" in x and x.mu.notna().any() else np.nan,
            eff=float(np.nanmean(x.eff)) if np.isfinite(x.eff).any() else np.nan,
            geo=float((1 - x.D_oracle).mean() / max((1 - x.dice_c).mean(), 1e-9)),
        )

    p = point(d)
    boots = {k: [] for k in p}
    for _ in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([groups[g] for g in pick])
        s = point(d.iloc[idx])
        for k in boots:
            boots[k].append(s[k])
    out = {"source": label, "n": len(d), "images": len(uniq)}
    out.update(p)
    for k in boots:
        arr = np.array([v for v in boots[k] if np.isfinite(v)])
        if arr.size == 0:
            out[k + "_lo"] = np.nan
            out[k + "_hi"] = np.nan
        else:
            out[k + "_lo"] = float(np.percentile(arr, 2.5))
            out[k + "_hi"] = float(np.percentile(arr, 97.5))
    return out


rows = []
w2 = pd.read_csv(f"{B}/w2.csv")
w2s = pd.read_csv(f"{B}/w2_sam.csv")
for tier in ["P0_tight", "S60", "S80", "L200", "D20", "J50"]:
    rows.append(stats_block(w2[w2.tier == tier], f"ISIC {tier}"))
for tier in ["S60", "S80"]:
    rows.append(stats_block(w2s[w2s.tier == tier], f"ISIC {tier} (SAM)"))
p1 = pd.read_csv(f"{B}/features_p1.csv")
rows.append(stats_block(p1, "P1 detector"))
for f, lab in [("features_kvasir.csv", "Kvasir heuristic"), ("features_busi.csv", "BUSI tiers")]:
    d = pd.read_csv(f"{B}/{f}")
    rows.append(stats_block(d[d.tier != "Mfar"] if lab.startswith("BUSI") else d, lab))

r = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(r[["source", "n", "kappa", "dice", "lam", "mu", "eff", "geo"]].round(3).to_string(index=False))
print()
print("bootstrap 95% half-widths:")
for _, x in r.iterrows():
    print("  %-22s kappa ±%.3f  dice ±%.3f  lam ±%.2fpp  mu ±%.2fpp  eff ±%.3f" % (
        x.source, (x.kappa_hi - x.kappa_lo) / 2, (x.dice_hi - x.dice_lo) / 2,
        50 * (x.lam_hi - x.lam_lo), 50 * (x.mu_hi - x.mu_lo) if np.isfinite(x.mu_hi) else float("nan"),
        (x.eff_hi - x.eff_lo) / 2))
r.to_csv("server_backup/bootstrap_geo.csv", index=False)
