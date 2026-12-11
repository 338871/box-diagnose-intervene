#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Feature extraction v3: adds 'miss' boxes and jitter-consistency features."""
import argparse, glob, os, time
import cv2, numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import SamModel

IMG = 1024
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def load_image(p):
    return cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def load_gt(p):
    return cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (IMG, IMG),
                      interpolation=cv2.INTER_NEAREST) > 127


def tight_box(m):
    ys, xs = np.where(m)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float64)


def clip_box(v):
    v = v.copy()
    v[0] = np.clip(v[0], 0, IMG - 2); v[1] = np.clip(v[1], 0, IMG - 2)
    v[2] = np.clip(v[2], v[0] + 1, IMG); v[3] = np.clip(v[3], v[1] + 1, IMG)
    return v


def make_boxes(b):
    x0, y0, x1, y1 = b
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    out = {"P0_tight": b.copy()}
    for s in (0.6, 0.8):
        out["S%02d" % int(s * 100)] = np.array([cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2])
    for s in (1.2, 1.5, 2.0):
        out["L%03d" % int(s * 100)] = np.array([cx - w * s / 2, cy - h * s / 2, cx + w * s / 2, cy + h * s / 2])
    for d in (0.1, 0.2):
        out["D%02d" % int(d * 100)] = b + np.array([d * w, d * h, d * w, d * h])
    rng = np.random.default_rng(0)
    out["J50"] = b + rng.uniform(-0.05, 0.05, size=4) * IMG
    # missing boxes
    out["Mfar"] = b + np.array([1.6 * w, 1.6 * h, 1.6 * w, 1.6 * h])
    out["Mtiny"] = np.array([cx - w * 0.15, cy - h * 0.15, cx + w * 0.15, cy + h * 0.15])
    return {k: clip_box(v) for k, v in out.items()}


def p2_box(img):
    h, w = img.shape[:2]
    s = 512
    small = cv2.resize(img, (s, s), interpolation=cv2.INTER_AREA)
    b = int(0.06 * s)
    ring = np.concatenate([small[:b].reshape(-1, 3), small[-b:].reshape(-1, 3),
                           small[:, :b].reshape(-1, 3), small[:, -b:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    d = np.linalg.norm(small.astype(np.float32) - bg, axis=2)
    d = cv2.GaussianBlur(d, (0, 0), 3)
    d = (d - d.min()) / (d.max() - d.min() + 1e-6)
    u8 = (d * 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx((u8 > t).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    cnts, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    x, y, ww, hh = cv2.boundingRect(np.vstack(cnts))
    if ww * hh < 0.001 * s * s or ww * hh > 0.95 * s * s:
        return None
    return np.array([x * w / s, y * h / s, (x + ww) * w / s, (y + hh) * h / s], np.float64)


def bmask(b):
    m = np.zeros((IMG, IMG), bool)
    x0, y0, x1, y1 = np.round(b).astype(int)
    m[max(0, y0):min(IMG, y1), max(0, x0):min(IMG, x1)] = True
    return m


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def base_feats(x, b, pred, prob, iou_score):
    bm = bmask(b)
    gray = x.astype(np.float32).mean(2)
    k = np.ones((25, 25), np.uint8)
    dil = cv2.dilate(bm.astype(np.uint8), k).astype(bool)
    ring = dil & ~bm
    fg = bm & pred
    if fg.sum() < 20:
        fg = bm
    ref = x.astype(np.float32)[fg].mean(0)
    ring_sim = np.nan
    if ring.sum():
        rd = np.linalg.norm(x.astype(np.float32)[ring] - ref, axis=1)
        ring_sim = float((rd < 45).mean())
    per = dil & ~cv2.erode(bm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    x0, y0, x1, y1 = b
    return dict(box_area=float((x1 - x0) * (y1 - y0) / IMG ** 2),
                box_aspect=float((x1 - x0) / max(y1 - y0, 1)),
                box_cx=float((x0 + x1) / 2 / IMG), box_cy=float((y0 + y1) / 2 / IMG),
                edge=float(x0 <= 1 or y0 <= 1 or x1 >= IMG - 1 or y1 >= IMG - 1),
                in_mean=float(gray[bm].mean()), in_std=float(gray[bm].std()),
                ring_mean=float(gray[ring].mean()) if ring.sum() else np.nan,
                contrast=float(abs(gray[bm].mean() - (gray[ring].mean() if ring.sum() else np.nan))),
                pred_area=float(pred.mean()), pred_in_box=float((pred & bm).sum() / max(pred.sum(), 1)),
                border_touch=float((pred & per).sum() / max(per.sum(), 1)),
                prob_mean=float(prob[bm].mean()), prob_max=float(prob[bm].max()),
                iou_score=float(iou_score), ring_sim=ring_sim)


def main(args):
    dev = "cuda"
    model = SamModel.from_pretrained(args.model).to(dev).eval()
    imgs = sorted(glob.glob(os.path.join(args.images, "*.jpg")))
    rows, t0 = [], time.time()
    for n, ip in enumerate(imgs):
        name = os.path.splitext(os.path.basename(ip))[0]
        gp = os.path.join(args.gt, name + "_segmentation.png")
        if not os.path.exists(gp):
            continue
        img = load_image(ip)
        h, w = img.shape[:2]
        g = load_gt(gp)
        if g.sum() < 50:
            continue
        x = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        xin = (x.astype(np.float32) - MEAN) / STD
        pv = torch.from_numpy(np.ascontiguousarray(xin.transpose(2, 0, 1))).unsqueeze(0).to(dev)
        boxes = make_boxes(tight_box(g))
        pb = p2_box(img)
        if pb is not None:
            boxes["P2"] = clip_box(pb * np.array([IMG / w, IMG / h, IMG / w, IMG / h]))
        names = list(boxes)
        # jitter variants: shift and scale
        jobs = [(k, boxes[k], "base") for k in names]
        for k in names:
            b = boxes[k]
            bw, bh = b[2] - b[0], b[3] - b[1]
            jobs.append((k, clip_box(b + np.array([0.02 * IMG, -0.02 * IMG, 0.02 * IMG, -0.02 * IMG])), "js"))
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            jobs.append((k, clip_box(np.array([cx - bw * .515, cy - bh * .515, cx + bw * .515, cy + bh * .515])), "jz"))
        bb = torch.from_numpy(np.stack([j[1] for j in jobs]).astype(np.float32)).unsqueeze(0).to(dev)
        with torch.no_grad():
            emb = model.get_image_embeddings(pv)
            out = model(image_embeddings=emb, input_boxes=bb, multimask_output=False)
            pm = out.pred_masks
            while pm.dim() > 4:
                pm = pm[:, :, 0]
            prob = torch.sigmoid(F.interpolate(pm, size=(IMG, IMG), mode="bilinear", align_corners=False)[0])
            pr = (prob > 0.5).cpu().numpy()
            sc = out.iou_scores[0, :, 0].cpu().numpy()
        masks = {k: [] for k in names}
        for (k, b, kind), m in zip(jobs, pr):
            masks[k].append(m)
        for k in names:
            b = boxes[k]
            m0, m1, m2 = masks[k]
            jit = [dice(m0, m1), dice(m0, m2), dice(m1, m2)]
            areas = np.array([m0.sum(), m1.sum(), m2.sum()], float)
            bm = bmask(b)
            outd = np.logical_xor(m1, m2) & ~bm
            bi = names.index(k)
            f = base_feats(x, b, m0, prob[bi].cpu().numpy(), sc[bi])
            f.update(dict(jit_iou=float(np.mean(jit)), jit_min=float(np.min(jit)),
                          area_cv=float(areas.std() / max(areas.mean(), 1)),
                          outside_disp=float(outd.mean())))
            # pooled MedSAM image-embedding similarity (box vs ring vs global)
            E = emb[0].cpu().numpy()
            m64 = cv2.resize(bm.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST).astype(bool)
            r64 = cv2.dilate(m64.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~m64
            if m64.sum() > 3:
                vb = E[:, m64].mean(1)
                vg = E.mean((1, 2))
                vr = E[:, r64].mean(1) if r64.sum() > 3 else vg
                cb = lambda u, v: float(u.dot(v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
                f.update(dict(sim_box_ring=cb(vb, vr), sim_box_glob=cb(vb, vg),
                              norm_box=float(np.linalg.norm(vb)), norm_ratio=float(np.linalg.norm(vb) / (np.linalg.norm(vg) + 1e-9))))
            else:
                f.update(dict(sim_box_ring=np.nan, sim_box_glob=np.nan, norm_box=np.nan, norm_ratio=np.nan))
            kap = float((g & bm).sum() / g.sum())
            f.update(dict(image=name, idx=n, tier=k, kappa=kap,
                          D_oracle=2 * kap / (1 + kap) if kap > 0 else 0.0,
                          dice_c=float(dice(m0 & bm, g)), n_out=int((g & ~bm).sum()),
                          gt_area=int(g.sum())))
            rows.append(f)
        if (n + 1) % 25 == 0:
            el = time.time() - t0
            print("%d/%d %.2fs/img eta %.0f min" % (n + 1, len(imgs), el / (n + 1), el / (n + 1) * (len(imgs) - n - 1) / 60), flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print("saved", args.out, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/box_robust/ckpt/medsam_vit_base")
    ap.add_argument("--images", default="/root/box_robust/data/hf_images")
    ap.add_argument("--gt", default="/root/box_robust/data/gt_clean/ISIC2018_Task1_Test_GroundTruth")
    ap.add_argument("--out", default="/root/box_robust/out/features4.csv")
    main(ap.parse_args())
