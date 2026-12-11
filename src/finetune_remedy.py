#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Does fine-tuning recover what the box removed?  MedSAM decoder fine-tuned with jittered boxes."""
import os, sys, json, time, glob
import numpy as np, torch, pandas as pd
from PIL import Image
from transformers import SamModel, SamProcessor

DATA = "/root/box_robust/data"
CKPT = "/root/box_robust/ckpt/medsam_vit_base"
OUT = "/root/remedy"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", flush=True)

# ---------------- data ----------------
parq = glob.glob(f"{DATA}/isic_hf/data/*.parquet")[0]
tab = pd.read_parquet(parq)
print("parquet columns:", tab.columns.tolist(), "rows", len(tab), flush=True)
img_col = "image" if "image" in tab.columns else tab.columns[0]
name_col = "image_id" if "image_id" in tab.columns else None


def load_image_bytes(row):
    v = row[img_col]
    if isinstance(v, dict):
        return v.get("bytes") or open(v["path"], "rb").read()
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    return open(v, "rb").read()


masks = {os.path.basename(p).replace("_segmentation.png", ""): p
         for p in glob.glob(f"{DATA}/gt_clean/ISIC2018_Task1_Test_GroundTruth/*_segmentation.png")}
print("masks", len(masks), flush=True)

# map parquet rows to mask files by matching the image id inside the name column or by order
ids = None
if name_col:
    ids = [str(x) for x in tab[name_col].tolist()]
else:
    ids = [os.path.basename(str(x)) for x in tab[img_col].tolist()] if tab[img_col].dtype == object else None
if ids is None or not set(ids[:5]) & set(list(masks)[:5]):
    ids = sorted(masks)
    print("falling back to sorted mask ids", flush=True)

rows = tab.to_dict("records")
recs = []
for i, r in enumerate(rows):
    name = ids[i]
    key = os.path.basename(str(name)).replace(".jpg", "").replace(".png", "")
    if key not in masks:
        continue
    recs.append((i, key))
print("matched", len(recs), flush=True)

# ---------------- boxes ----------------
def tight_box(m):
    ys, xs = np.where(m > 0)
    if len(ys) == 0:
        return None
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)


def scale_box(b, s, dx=0.0, dy=0.0, W=None, H=None):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = (b[2] - b[0]) * s, (b[3] - b[1]) * s
    cx += dx * w; cy += dy * h
    out = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    if W is not None:
        out[[0, 2]] = out[[0, 2]].clip(0, W)
        out[[1, 3]] = out[[1, 3]].clip(0, H)
    return out


# ---------------- model ----------------
proc = SamProcessor.from_pretrained(CKPT)
model = SamModel.from_pretrained(CKPT).to(DEV)
for p in model.vision_encoder.parameters():
    p.requires_grad = False
for p in model.prompt_encoder.parameters():
    p.requires_grad = True
for p in model.mask_decoder.parameters():
    p.requires_grad = True
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("trainable params %.1fM" % (n_tr / 1e6), flush=True)


def predict(img, box):
    W, H = img.size
    inputs = proc(img, input_boxes=[[[float(box[0]), float(box[1]), float(box[2]), float(box[3])]]],
                  return_tensors="pt").to(DEV)
    with torch.no_grad():
        out = model(**inputs, multimask_output=False)
    m = proc.image_processor.post_process_masks(out.pred_masks.cpu(),
                                                inputs["original_sizes"].cpu(),
                                                inputs["reshaped_input_sizes"].cpu())[0]
    return (m[0, 0].numpy() > 0).astype(np.uint8)


def metrics(pred, gt, box):
    pb = np.zeros_like(gt); pb[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = 1
    inter = (pred & gt).sum(); s = pred.sum() + gt.sum()
    dice = 2 * inter / s if s else 1.0
    outside = pred & (1 - pb)
    lam = outside.sum() / max(pred.sum(), 1)
    lost = gt & (1 - pb)
    mu = (pred & lost).sum() / max(lost.sum(), 1)
    kappa = (gt & pb).sum() / max(gt.sum(), 1)
    return dict(dice=float(dice), lam=float(lam), mu=float(mu), kappa=float(kappa))


# ---------------- split ----------------
rng = np.random.default_rng(0)
idx = rng.permutation(len(recs))
test_ids = [recs[i] for i in idx[:300]]
train_ids = [recs[i] for i in idx[300:]]

TIERS = [("tight", 1.0), ("0.8x", 0.8), ("0.6x", 0.6)]


def evaluate(tag):
    model.eval()
    out = []
    for (i, key) in test_ids:
        img = Image.open(__import__("io").BytesIO(load_image_bytes(rows[i]))).convert("RGB")
        gt = (np.array(Image.open(masks[key]).convert("L")) > 127).astype(np.uint8)
        tb = tight_box(gt)
        if tb is None:
            continue
        for tname, s in TIERS:
            box = scale_box(tb, s, W=img.size[0], H=img.size[1])
            pred = predict(img, box)
            d = metrics(pred, gt, box)
            d.update(image=key, tier=tname)
            out.append(d)
    df = pd.DataFrame(out)
    df.to_csv(f"{OUT}/eval_{tag}.csv", index=False)
    print("== %s ==" % tag, flush=True)
    print(df.groupby("tier")[["dice", "lam", "mu", "kappa"]].mean().round(3).to_string(), flush=True)
    return df


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "base"):
        evaluate("baseline")
    if mode in ("all", "train"):
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
        EPOCHS = 6
        t0 = time.time()
        for ep in range(EPOCHS):
            perm = rng.permutation(len(train_ids))
            tot, n = 0.0, 0
            for bi in perm:
                i, key = train_ids[bi]
                img = Image.open(__import__("io").BytesIO(load_image_bytes(rows[i]))).convert("RGB")
                gt = (np.array(Image.open(masks[key]).convert("L")) > 127).astype(np.uint8)
                tb = tight_box(gt)
                if tb is None:
                    continue
                s = rng.uniform(0.7, 1.3)
                box = scale_box(tb, s, rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), img.size[0], img.size[1])
                inputs = proc(img, input_boxes=[[[float(box[0]), float(box[1]), float(box[2]), float(box[3])]]],
                              return_tensors="pt").to(DEV)
                tgt = torch.nn.functional.interpolate(
                    torch.from_numpy(gt)[None, None].float().to(DEV), size=(256, 256), mode="nearest")
                out = model(**inputs, multimask_output=False)
                logits = out.pred_masks[:, 0]
                bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, tgt)
                pr = torch.sigmoid(logits)
                dice = 1 - (2 * (pr * tgt).sum() + 1) / (pr.sum() + tgt.sum() + 1)
                loss = bce + dice
                opt.zero_grad(); loss.backward(); opt.step()
                tot += float(loss); n += 1
                if n % 50 == 0:
                    print("  ep%d %d/%d loss %.4f  %.0fs" % (ep, n, len(train_ids), tot / n, time.time() - t0), flush=True)
            print("epoch %d mean loss %.4f" % (ep, tot / max(n, 1)), flush=True)
        torch.save({"prompt_encoder": model.prompt_encoder.state_dict(),
                    "mask_decoder": model.mask_decoder.state_dict()}, f"{OUT}/medsam_jitter.pt")
        print("saved adapter", flush=True)
        evaluate("finetuned")
