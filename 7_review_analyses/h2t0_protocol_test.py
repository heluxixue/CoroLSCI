# -*- coding: utf-8 -*-
"""h2t0_protocol_test.py — protocol diagnosis for the published heart-2 T0
value (1053.0 a.u.).

Hypothesis: phase_a3_perf_mfr_orig may have used the session-global
p1-p99 (C2) rather than the per-frame p1-p99 (C1). One inference per
stride-20 frame under each protocol, then compare.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Project\CC_Project\激光散斑pure")
from seg_common import ResUNet, PAD_H, PAD_W

ROOT = r"D:\Project\CC_Project\激光散斑数据2\newdata"
MODEL = os.path.join(ROOT, "finetune", "seg_I_heart2.pt")
RAW_I = os.path.join(ROOT, "整段数据_2641帧", "光强_intensity.npy")
RAW_V = os.path.join(ROOT, "整段数据_2641帧", "方差_variance.npy")
hdr = json.load(open(os.path.join(ROOT, "文件头信息.json"), encoding="utf-8"))
gain, coh = hdr["signal_gain"], hdr["coherence_factor"]

dev = torch.device("cuda")
model = ResUNet().to(dev)
model.load_state_dict(torch.load(MODEL, map_location=dev))
model.eval()

I = np.load(RAW_I, mmap_mode="r")
V = np.load(RAW_V, mmap_mode="r")
n, H, W = I.shape
PH, PW = PAD_H, PAD_W

# session-global p1-p99
sall = np.asarray(I[::50]).ravel()
sall = sall[np.isfinite(sall)]
rng_global = (float(np.percentile(sall, 1)), float(np.percentile(sall, 99)))
print("global range:", rng_global)


def infer(img, rng):
    fin = np.isfinite(img)
    lo, hi = np.percentile(img[fin], [1, 99]) if rng is None else rng
    f = np.clip((img - lo) / (hi - lo), 0, 1)
    x = torch.from_numpy(np.repeat(f[None].astype(np.float32), 3, 0))
    xp = F.pad(x, (0, PW - W, 0, PH - H)).unsqueeze(0).to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda"):
        p = torch.sigmoid(model(xp).float())
    return p[0, 0, :H, :W].cpu().numpy() > 0.5


idx = list(range(0, n, 20))
for tag, rng in [("C1_perframe", None), ("C2_sessionglobal", rng_global)]:
    vals = []
    for t in idx:
        m = infer(np.asarray(I[t], np.float64), rng)
        if not m.any():
            continue
        Im = np.asarray(I[t], np.float64)[m].mean()
        Vm = np.asarray(V[t], np.float64)[m].mean()
        C = coh * np.sqrt(abs(Vm)) / max(Im, 1e-9)
        vals.append(gain * (1.0 / C - 1.0))
    vals = np.array(vals)
    print(f"{tag}: n={len(vals)} mean={vals.mean():.1f} sd={vals.std():.1f}")
print("published: 1053.0 ± 182.8 (n=133)")
