#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GroundingDINO-T zero-shot boxes (P1) on ISIC test images."""
import glob, os, sys, time
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

MODEL = "IDEA-Research/grounding-dino-tiny"
IMAGES = "/root/box_robust/data/hf_images"
OUT = "/root/box_robust/out/p1_boxes.csv"

proc = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).cuda().eval()
print("model loaded", flush=True)

rows, t0 = [], time.time()
files = sorted(glob.glob(os.path.join(IMAGES, "*.jpg")))
for i, f in enumerate(files):
    name = os.path.splitext(os.path.basename(f))[0]
    img = Image.open(f).convert("RGB")
    inputs = proc(images=img, text="lesion.", return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_grounded_object_detection(
        out, inputs.input_ids, box_threshold=0.15, text_threshold=0.15,
        target_sizes=[img.size[::-1]])[0]
    if len(res["boxes"]):
        sc = res["scores"].cpu().numpy()
        j = int(np.argmax(sc))
        b = res["boxes"][j].cpu().numpy()
        rows.append(dict(image=name, x0=float(b[0]), y0=float(b[1]), x1=float(b[2]), y1=float(b[3]),
                         score=float(sc[j]), n_boxes=len(res["boxes"])))
    else:
        rows.append(dict(image=name, x0=np.nan, y0=np.nan, x1=np.nan, y1=np.nan, score=0.0, n_boxes=0))
    if (i + 1) % 100 == 0:
        el = time.time() - t0
        print("%d/%d %.2fs/img eta %.0f min" % (i + 1, len(files), el / (i + 1), el / (i + 1) * (len(files) - i - 1) / 60), flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
pd.DataFrame(rows).to_csv(OUT, index=False)
print("saved", OUT, len(rows), flush=True)
