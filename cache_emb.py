#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cache MedSAM image embeddings (float16) for fast head training."""
import glob, os
import cv2, numpy as np, torch
from transformers import SamModel

IMG = 1024
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
OUT = "/root/box_robust/emb_cache"
os.makedirs(OUT, exist_ok=True)

model = SamModel.from_pretrained("/root/box_robust/ckpt/medsam_vit_base").cuda().eval()
files = sorted(glob.glob("/root/box_robust/data/hf_images/*.jpg"))
print("images", len(files), flush=True)
for i, ip in enumerate(files):
    name = os.path.splitext(os.path.basename(ip))[0]
    dst = os.path.join(OUT, name + ".npy")
    if os.path.exists(dst):
        continue
    img = cv2.cvtColor(cv2.imread(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    x = cv2.resize(img, (IMG, IMG)).astype(np.float32)
    x = (x - MEAN) / STD
    pv = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).cuda()
    with torch.no_grad():
        e = model.get_image_embeddings(pv)[0].float().cpu().numpy().astype(np.float16)
    np.save(dst, e)
    if (i + 1) % 100 == 0:
        print(i + 1, flush=True)
print("done")
