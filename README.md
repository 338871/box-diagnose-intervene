# Diagnose the box, then choose the intervention

Code and derived tables for the manuscript *"Diagnose the box, then choose the intervention: box truncation is largely irrecoverable within the box interface, but detectable and partly avoidable"*.

The repository does **not** redistribute the medical images. It ships the derived per-box feature tables and the per-box outcome tables, so every number in the paper can be recomputed with a CPU in minutes. The scripts that produce those tables from images and checkpoints are included for completeness and need a GPU.

## What is here

```
data/      per-box tables (one row per image-box pair)
results/   per-split and per-model outputs quoted in the paper
src/       analysis scripts; the GPU probes are marked below
```

Two groups of scripts:

* **CPU only** (all you need for the tables and figures in the paper):
  `image_independent_eval.py`, `five_fold_cv.py`, `split_variation.py`, `fig13_split_variation.py`,
  `value_of_asking.py`, `selector_over_actions.py`, `action_classifier.py`, `fewshot_adaptation.py`,
  `bootstrap_geometric.py`, `cluster_bootstrap_busi.py`, `image_disjoint_detector.py`
* **GPU** (regenerate `data/` from images and checkpoints):
  `tighten_repairs.py`, `tighten_train_outcomes.py`, and the older probes in the repository root
  (`feat3.py`, `feat4.py`, `w2_probe.py`, `probe_human.py`, `p1_detect.py`, ...)

## Reproducing the numbers

| Paper claim | Script | Input |
|---|---|---|
| Table 2 (κ, Dice, λ, μ, efficiency per box source) | `src/bootstrap_geometric.py` | `data/w2_medsam.csv`, `features_*.csv` |
| Bootstrap intervals and the geometric share of the loss | `src/bootstrap_geometric.py` | same |
| Table 3 detector AUC, PR-AUC, precision/recall | `src/image_independent_eval.py` | `data/features3.csv`, `features_p1.csv` |
| Image-disjoint detector (0.963 vs 0.972) | `src/image_disjoint_detector.py` | same |
| BUSI cluster bootstrap (7117 boxes from 647 images) | `src/cluster_bootstrap_busi.py` | `data/features_busi.csv` |
| Matched-IoU counterfactual (Fig. 6) | `results/matched_iou_summary.csv`, `data/matched_iou.csv` | — |
| Value of asking (Fig. 11): 0.55 vs 0.23 at 20% | `src/value_of_asking.py` | `data/features3.csv`, `features_p1.csv` |
| Selector over three actions (Table 9, Fig. 12) | `src/selector_over_actions.py` | `data/selector_policy.csv`, `results/selector_policy_three_actions.csv` |
| Tightening repairs (Table 10) | `src/tighten_repairs.py` (GPU) or `data/tighten_p1.csv` | — |
| Selector with repairs, five-fold CV (60%) | `src/five_fold_cv.py` | `data/tighten_train.csv`, `tighten_p1.csv` |
| Half-split sensitivity, 40 draws (63% ± 9%, Fig. 13) | `src/split_variation.py` | same |
| Direct action classifier (negative result) | `src/action_classifier.py` | same |
| Few-shot adaptation to Kvasir/BUSI | `src/fewshot_adaptation.py` | `data/features3.csv`, `features_kvasir.csv`, `features_busi.csv` |
| Interface experiment (Section 5.9) | `data/pilot_prompt_*.csv`, `data/interface_*.csv`, `data/medsam2_*.csv` | — |

Every script expects the tables in `data/`; set `DATA=/path/to/data` if you keep them elsewhere. The
scripts are the ones that produced the paper and are left as they were run, so paths inside them are
absolute (`/root/box_robust/out`); change that one constant at the top.

## Data sources

* ISIC 2018 Task 1 (test partition) — <https://challenge.isic-archive.com/>
* Kvasir-SEG — <https://datasets.simula.no/kvasir-seg/>
* BUSI — <https://scholar.cu.edu.eg/?q=afahmy/pages/dataset>
* MedSAM ViT-B, SAM ViT-B — public transformers conversions
* MedSAM2 — `wanglab/MedSAM2`, loaded with the official `sam2` package (`sam2.1_hiera_t`)

## What the tables contain

Each row of `features3.csv`, `features_p1.csv`, `features_busi.csv`, `features_kvasir.csv` is one
(image, box) pair with the 21 label-free descriptors, the coverage κ, the ceiling D_oracle, and the
Dice of the clipped and unclipped predictions. `tighten_*.csv` hold the outcome of every repair
variant on the same boxes. `matched_iou.csv` holds the paired counterfactual (182 images × 3 families
× 4 IoU targets). `interface_*.csv` and `medsam2_*.csv` hold the prompt-interface experiment.

## Citation

See `CITATION.cff`. If you use the tables, please cite the paper and the Zenodo archive.

## License

MIT for the code; the derived tables are released under CC BY 4.0.

## Experiments added after the first release

* `src/finetune_remedy.py` — MedSAM decoder fine-tuned with jittered boxes (Section 5.14).
  Baseline and fine-tuned per-box results in `results/remedy_baseline.csv` and `results/remedy_finetuned.csv`.
  Needs the ISIC images and the MedSAM checkpoint; six epochs on one 2080 Ti.
* `src/fusion_strict_split.py` — the dual-evidence fusion under a strictly image-disjoint split
  (train on the tier boxes of images 1-500, score the detector boxes of images 501-1000):
  feature detector 0.966, head 0.956, rank-average fusion 0.973 (w = 0.5) and 0.975 (w = 0.7) (Section 5.8).
