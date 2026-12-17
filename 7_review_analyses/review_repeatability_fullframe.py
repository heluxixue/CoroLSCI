# -*- coding: utf-8 -*-
"""review_repeatability_fullframe.py — full-frame half-split repeatability
RC95 of session means.

Replicates the phase_a half-split protocol: per-session full-frame P_mfr
series -> random half splits (each side takes half, without replacement,
500 repeats) -> SD of half-session mean differences (sigma_d) ->
RC95 = 1.96*sigma_d. Compared with the published 72--85 a.u.
(stride-20 protocol, T2-T6).
Output: pure/review_repeatability_fullframe.json
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

PURE = r"D:\Project\CC_Project\激光散斑pure"
EXE = os.path.join(PURE, "DAT解析结果", "第三版执行")
NEW = r"D:\Project\CC_Project\激光散斑心脏1和心脏2新增数据\解析结果"
T2DIR = os.path.join(PURE, "DAT解析结果", "整段数据_2641帧")
T2_MASK_DIRS = [os.path.join(EXE, f"segmentation_{s}", "masks_raw")
                for s in ("0-10s", "10-20s", "20-30s", "后30s")]
SESSIONS = [("T2", T2DIR), ("T3", os.path.join(NEW, "zhuxin1_4_20260709-7use")),
            ("T4", os.path.join(NEW, "zhuxin1_5_20260709-10")),
            ("T5", os.path.join(NEW, "zhuxin1_6_20260709-12")),
            ("T6", os.path.join(NEW, "zhuxin1_7_20260709-13"))]
SEED = 2026


def fill_small_holes(mask, max_px=10):
    bg = (mask == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=8)
    if n <= 1:
        return mask
    out = mask.copy()
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    for i in range(1, n):
        if i in border:
            continue
        if stats[i, cv2.CC_STAT_AREA] <= max_px:
            out |= (lab == i)
    return out


def main():
    t0 = time.time()
    rng = np.random.RandomState(SEED)
    res = {"protocol": "full-frame 44Hz, deployed masks (no fill); 500 random half "
                       "splits per session, RC95=1.96*sigma_d, seed 2026",
           "sessions": {}}
    for tag, data_dir in SESSIONS:
        ts = time.time()
        if tag == "T2":
            h = json.load(open(os.path.join(os.path.dirname(data_dir),
                                            "文件头信息.json"),
                               encoding="utf-8"))
            I = np.load(os.path.join(data_dir, "光强_intensity.npy"),
                        mmap_mode="r")
            V = np.load(os.path.join(data_dir, "方差_variance.npy"),
                        mmap_mode="r")
            files = []
            for d in T2_MASK_DIRS:
                files += sorted(os.path.join(d, f) for f in os.listdir(d)
                                if f.endswith(".npy"))
        else:
            h = json.load(open(os.path.join(data_dir, "文件头信息.json"),
                               encoding="utf-8"))
            I = np.load(os.path.join(data_dir, "光强_intensity.npy"),
                        mmap_mode="r")
            V = np.load(os.path.join(data_dir, "方差_variance.npy"),
                        mmap_mode="r")
            files = [os.path.join(data_dir, "masks", f"{t:05d}.npy")
                     for t in range(I.shape[0])]
        gain, coh = h["signal_gain"], h["coherence_factor"]
        n = len(files)
        pmfr = np.zeros(n)
        for t, fp in enumerate(files):
            m = np.load(fp) > 0
            if not m.any():
                pmfr[t] = np.nan
                continue
            Im = np.asarray(I[t], np.float64)[m].mean()
            Vm = np.asarray(V[t], np.float64)[m].mean()
            C = coh * np.sqrt(abs(Vm)) / max(Im, 1e-9)
            pmfr[t] = gain * (1.0 / C - 1.0)
        idx = np.arange(n)
        diffs = []
        for _ in range(500):
            rng.shuffle(idx)
            a, b = idx[:n // 2], idx[n // 2:]
            diffs.append(np.nanmean(pmfr[a]) - np.nanmean(pmfr[b]))
        sd_d = float(np.std(diffs))
        rc95 = float(1.96 * sd_d)
        res["sessions"][tag] = {"rc95": round(rc95, 1),
                                "sigma_d": round(sd_d, 2),
                                "mean": round(float(np.nanmean(pmfr)), 1)}
        print(f"[{tag}] RC95 = {rc95:.1f} a.u. (mean {np.nanmean(pmfr):.1f}) "
              f"({time.time()-ts:.0f}s)", flush=True)
    dst = os.path.join(PURE, "review_repeatability_fullframe.json")
    json.dump(res, open(dst, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"-> {dst}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
