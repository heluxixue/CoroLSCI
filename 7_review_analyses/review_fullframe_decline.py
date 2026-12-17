# -*- coding: utf-8 -*-
"""review_fullframe_decline.py — full-frame (44-Hz) reanalysis of the
heart-1 longitudinal decline (R3.1 aliasing question).

Against the canonical stride-20 version of compute_review4.py
(22.0% [19.7, 24.1]):
  - every frame of each session (2641) computes area_mm2 and P_mfr
    (same formulas as the heart-3/4 stride-20 subsample)
  - 12 x 5-s blocks (remainder merged into the final block), block
    bootstrap B=4000 seed 2026
  - reports the full-frame vs stride-20 decline point estimate, CI,
    and block-mean differences
Output: pure/review_fullframe_decline.json
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

PURE = r"D:\Project\CC_Project\激光散斑pure"
EXE = os.path.join(PURE, "DAT解析结果", "第三版执行")
NEW = r"D:\Project\CC_Project\激光散斑心脏1和心脏2新增数据\解析结果"
T2DIR = os.path.join(PURE, "DAT解析结果", "整段数据_2641帧")
T2_MASK_DIRS = [os.path.join(EXE, f"segmentation_{s}", "masks_raw")
                for s in ("0-10s", "10-20s", "20-30s", "后30s")]
SESSIONS = [("T2", T2DIR, None),
            ("T3", os.path.join(NEW, "zhuxin1_4_20260709-7use"), None),
            ("T4", os.path.join(NEW, "zhuxin1_5_20260709-10"), None),
            ("T5", os.path.join(NEW, "zhuxin1_6_20260709-12"), None),
            ("T6", os.path.join(NEW, "zhuxin1_7_20260709-13"), None)]
B, SEED = 4000, 2026
STRIDE_REF = 20


def session_paths(tag):
    data_dir = SESSIONS[[s[0] for s in SESSIONS].index(tag)][1]
    if tag == "T2":
        h = json.load(open(os.path.join(os.path.dirname(data_dir),
                                        "文件头信息.json"), encoding="utf-8"))
        I = np.load(os.path.join(data_dir, "光强_intensity.npy"), mmap_mode="r")
        V = np.load(os.path.join(data_dir, "方差_variance.npy"), mmap_mode="r")
        files = []
        for d in T2_MASK_DIRS:
            files += sorted(os.path.join(d, f) for f in os.listdir(d)
                            if f.endswith(".npy"))
    else:
        h = json.load(open(os.path.join(data_dir, "文件头信息.json"),
                           encoding="utf-8"))
        I = np.load(os.path.join(data_dir, "光强_intensity.npy"), mmap_mode="r")
        V = np.load(os.path.join(data_dir, "方差_variance.npy"), mmap_mode="r")
        files = [os.path.join(data_dir, "masks", f"{t:05d}.npy")
                 for t in range(I.shape[0])]
    return float(h["resolution_mm_per_pixel"]), h["signal_gain"], \
        h["coherence_factor"], I, V, files


def blocks_of(n, n_blocks=12):
    """12 个连续块, 余数并入末块 (与 compute_review4 相同)"""
    base = n // n_blocks
    bounds = [i * base for i in range(n_blocks)] + [n]
    return list(zip(bounds[:-1], bounds[1:]))


def main():
    t0 = time.time()
    res = {"protocol": "full-frame 44 Hz, 12x5s blocks (remainder in final), "
                       f"B={B}, seed={SEED}; reference: canonical stride-{STRIDE_REF} version",
           "sessions": {}, "decline": {}}
    pmfr_blocks, area_blocks = {}, {}
    for tag, _, _ in SESSIONS:
        ts = time.time()
        r_t, gain, coh, I, V, files = session_paths(tag)
        n = len(files)
        areas = np.zeros(n)
        pmfr = np.zeros(n)
        for t, fp in enumerate(files):
            m = np.load(fp) > 0
            if not m.any():
                areas[t], pmfr[t] = np.nan, np.nan
                continue
            areas[t] = m.sum() * r_t ** 2
            Im = np.asarray(I[t], np.float64)[m].mean()
            Vm = np.asarray(V[t], np.float64)[m].mean()
            C = coh * np.sqrt(abs(Vm)) / max(Im, 1e-9)
            pmfr[t] = gain * (1.0 / C - 1.0)
        bl = blocks_of(n)
        pmfr_blocks[tag] = [float(np.nanmean(pmfr[a:b])) for a, b in bl]
        area_blocks[tag] = [float(np.nanmean(areas[a:b])) for a, b in bl]
        # stride-20 reference block means (same subsample as the canonical version)
        idx = list(range(0, n, STRIDE_REF))
        p20 = pmfr[idx]
        bl20 = blocks_of(len(idx))
        pmfr20_blocks = [float(np.nanmean(p20[a:b])) for a, b in bl20]
        diff = np.abs(np.array(pmfr_blocks[tag]) -
                      np.array(pmfr20_blocks[:len(bl)]))
        res["sessions"][tag] = {
            "n_frames": n, "r_mm_per_px": r_t,
            "pmfr_mean": round(float(np.nanmean(pmfr)), 2),
            "pmfr_sd": round(float(np.nanstd(pmfr)), 2),
            "area_mm2_mean": round(float(np.nanmean(areas)), 1),
            "block_mean_absdiff_stride20": round(float(diff.mean()), 3),
        }
        print(f"[{tag}] {n}帧 ({time.time()-ts:.0f}s) | P_mfr "
              f"{res['sessions'][tag]['pmfr_mean']} a.u. | 块均值|Δ|(全帧-子样) "
              f"{res['sessions'][tag]['block_mean_absdiff_stride20']}",
              flush=True)

    tags = [s[0] for s in SESSIONS]
    rng = np.random.RandomState(SEED)

    def decline(key):
        bm = {t: np.array(v) for t, v in (pmfr_blocks if key == "pmfr"
                                          else area_blocks).items()}
        base = bm["T2"].mean()
        obs = (bm["T6"].mean() - base) / base * 100
        boots = []
        for _ in range(B):
            mu = {t: rng.choice(v, len(v), replace=True).mean()
                  for t, v in bm.items()}
            boots.append((mu["T6"] - mu["T2"]) / mu["T2"] * 100)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"observed_pct": round(obs, 2),
                "ci95": [round(float(lo), 1), round(float(hi), 1)]}

    res["decline"]["pmfr_full_frame"] = decline("pmfr")
    res["decline"]["area_full_frame"] = decline("area")
    res["decline"]["pmfr_stride20_reference"] = {"observed_pct": -22.0,
                                                 "ci95": [19.7, 24.1]}
    print(f"\n全帧 P_mfr 下降: {res['decline']['pmfr_full_frame']}")
    print(f"全帧 面积变化: {res['decline']['area_full_frame']}")
    print(f"stride-20 canonical reference: -22.0% [19.7, 24.1]")
    dst = os.path.join(PURE, "review_fullframe_decline.json")
    json.dump(res, open(dst, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"-> {dst}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
