# -*- coding: utf-8 -*-
"""review_area_perturbation_fullframe.py — full-frame +-1 px AREA perturbation

Companion to review_sensitivity_fullframe.py (which covers P_mfr): the
published area-perturbation endpoints (-2.6%/-1.3% vs -2.1% baseline) came
from the stride-20 sampling; this script recomputes them on the full-frame
44-Hz series so both families share the same sampling basis.
Output: pure/review_area_perturbation_fullframe.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import binary_erosion, binary_dilation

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


def main():
    t0 = time.time()
    res = {"protocol": "full-frame 44Hz deployed masks (no fill), area in mm2 "
                       "with per-session header calibration; +-1 px "
                       "erosion/dilation; T2->T6 net change",
           "sessions": {}, "change_pct": {}}
    means = {"base": {}, "erode": {}, "dilate": {}}
    for tag, data_dir in SESSIONS:
        ts = time.time()
        if tag == "T2":
            h = json.load(open(os.path.join(os.path.dirname(data_dir),
                                            "文件头信息.json"),
                               encoding="utf-8"))
            files = []
            for d in T2_MASK_DIRS:
                files += sorted(os.path.join(d, f) for f in os.listdir(d)
                                if f.endswith(".npy"))
        else:
            h = json.load(open(os.path.join(data_dir, "文件头信息.json"),
                               encoding="utf-8"))
            files = [os.path.join(data_dir, "masks", f"{t:05d}.npy")
                     for t in range(
                         np.load(os.path.join(data_dir, "光强_intensity.npy"),
                                 mmap_mode="r").shape[0])]
        r_t = float(h["resolution_mm_per_pixel"])
        areas = {"base": [], "erode": [], "dilate": []}
        for fp in files:
            m = np.load(fp) > 0
            if not m.any():
                for k in areas:
                    areas[k].append(np.nan)
                continue
            areas["base"].append(m.sum() * r_t ** 2)
            areas["erode"].append(
                binary_erosion(m, iterations=1).sum() * r_t ** 2)
            areas["dilate"].append(
                binary_dilation(m, iterations=1).sum() * r_t ** 2)
        for k in areas:
            means[k][tag] = float(np.nanmean(areas[k]))
        res["sessions"][tag] = {
            "n_frames": len(files),
            "base": round(means["base"][tag], 1),
            "erode": round(means["erode"][tag], 1),
            "dilate": round(means["dilate"][tag], 1)}
        print(f"[{tag}] {len(files)}f base {means['base'][tag]:.1f} | erode "
              f"{means['erode'][tag]:.1f} | dilate {means['dilate'][tag]:.1f} "
              f"({time.time()-ts:.0f}s)", flush=True)

    b2, b6 = means["base"]["T2"], means["base"]["T6"]
    res["change_pct"] = {
        "baseline": round(100 * (b6 - b2) / b2, 1),
        "erode": round(100 * (means["erode"]["T6"] -
                              means["erode"]["T2"]) /
                       means["erode"]["T2"], 1),
        "dilate": round(100 * (means["dilate"]["T6"] -
                               means["dilate"]["T2"]) /
                        means["dilate"]["T2"], 1),
        "published_stride20_reference": {"baseline": -2.1, "erode": -2.6,
                                         "dilate": -1.3},
    }
    print("\nfull-frame area changes:", res["change_pct"])
    dst = os.path.join(PURE, "review_area_perturbation_fullframe.json")
    json.dump(res, open(dst, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"-> {dst}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
