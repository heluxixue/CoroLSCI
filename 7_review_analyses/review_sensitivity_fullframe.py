# -*- coding: utf-8 -*-
"""review_sensitivity_fullframe.py — full-frame longitudinal sensitivity
reanalysis (companion to the full-frame switch).

1) Full-frame P_mfr under the three candidate ranges — C1 (per-frame),
   C2 (session-global), C3 (calibration-session global): C1 reuses the
   deployed masks; C2/C3 require GPU re-inference (seg_I_seed0.pt,
   heart-1 T2-T6, all frames).
2) +/-1 px boundary perturbation (binary_erosion/dilation on the
   deployed masks), full-frame P_mfr.
3) T2->T6 decline (session means) per variant — compared with the
   published stride-20 sensitivity 22.0/22.0/22.9 (C1/C2/C3) and
   22.0->22.4/21.8 (erode/dilate).
Output: pure/review_sensitivity_fullframe.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, binary_dilation
from seg_common import ResUNet

sys.stdout.reconfigure(encoding="utf-8")

PURE = r"D:\Project\CC_Project\激光散斑pure"
EXE = os.path.join(PURE, "DAT解析结果", "第三版执行")
NEW = r"D:\Project\CC_Project\激光散斑心脏1和心脏2新增数据\解析结果"
T2DIR = os.path.join(PURE, "DAT解析结果", "整段数据_2641帧")
T2_MASK_DIRS = [os.path.join(EXE, f"segmentation_{s}", "masks_raw")
                for s in ("0-10s", "10-20s", "20-30s", "后30s")]
MODEL_H1 = os.path.join(EXE, "segmentation", "models", "seg_I_seed0.pt")
ORIG_H1_I = os.path.join(T2DIR, "光强_intensity.npy")
SESSIONS = [("T2", T2DIR), ("T3", os.path.join(NEW, "zhuxin1_4_20260709-7use")),
            ("T4", os.path.join(NEW, "zhuxin1_5_20260709-10")),
            ("T5", os.path.join(NEW, "zhuxin1_6_20260709-12")),
            ("T6", os.path.join(NEW, "zhuxin1_7_20260709-13"))]


def fill_small_holes(mask, max_px=10):
    from scipy.ndimage import label
    lab, n = label(~mask)
    if n == 0:
        return mask
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    out = mask.copy()
    for i in range(1, n + 1):
        if i in border:
            continue
        comp = lab == i
        if comp.sum() <= max_px:
            out |= comp
    return out


def session_setup(tag):
    data_dir = dict(SESSIONS)[tag]
    if tag == "T2":
        h = json.load(open(os.path.join(os.path.dirname(data_dir),
                                        "文件头信息.json"), encoding="utf-8"))
        I = np.load(os.path.join(data_dir, "光强_intensity.npy"), mmap_mode="r")
        V = np.load(os.path.join(data_dir, "方差_variance.npy"), mmap_mode="r")
        files = []
        for d in T2_MASK_DIRS:
            files += sorted(os.path.join(d, f) for f in os.listdir(d)
                            if f.endswith(".npy"))
        base_masks = [np.load(fp) > 0 for fp in files]
    else:
        h = json.load(open(os.path.join(data_dir, "文件头信息.json"),
                           encoding="utf-8"))
        I = np.load(os.path.join(data_dir, "光强_intensity.npy"), mmap_mode="r")
        V = np.load(os.path.join(data_dir, "方差_variance.npy"), mmap_mode="r")
        base_masks = [np.load(os.path.join(data_dir, "masks", f"{t:05d}.npy"))
                      > 0 for t in range(I.shape[0])]
    return h, I, V, base_masks


def pmfr_of(mask, It, Vt, gain, coh):
    if not mask.any():
        return np.nan
    Im = np.asarray(It, np.float64)[mask].mean()
    Vm = np.asarray(Vt, np.float64)[mask].mean()
    C = coh * np.sqrt(abs(Vm)) / max(Im, 1e-9)
    return gain * (1.0 / C - 1.0)


def session_mean_pmfr(masks, I, V, gain, coh):
    out = np.zeros(len(masks))
    for t, m in enumerate(masks):
        out[t] = pmfr_of(m, I[t], V[t], gain, coh)
    return float(np.nanmean(out))


def infer_session_alt(model, dev, I, rng, PH, PW, H, W):
    """GPU re-inference: full-frame masks under fixed range rng (single-frame,
    consistent with the original protocol)"""
    n = I.shape[0]
    out = []
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for s in range(0, n):
            img = np.asarray(I[s], np.float64)
            fin = np.isfinite(img)
            lo, hi = (np.percentile(img[fin], 1), np.percentile(img[fin], 99)) \
                if rng is None else rng
            f = np.clip((img - lo) / (hi - lo), 0, 1)
            x = torch.from_numpy(np.repeat(f[None].astype(np.float32), 3, 0))
            xp = F.pad(x, (0, PW - W, 0, PH - H)).unsqueeze(0).to(dev)
            p = torch.sigmoid(model(xp).float())
            out.append(p[0, 0, :H, :W].cpu().numpy() > 0.5)
    return out


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    # C2 session-global range (full-frame estimate) + C3 calibration range
    I_c = np.load(ORIG_H1_I, mmap_mode="r")
    sc = np.asarray(I_c[::50]).ravel()
    sc = sc[np.isfinite(sc)]
    CAL_R = (float(np.percentile(sc, 1)), float(np.percentile(sc, 99)))

    res = {"sessions": {}, "decline_pct": {}}
    means = {"C1": {}, "C2": {}, "C3": {}, "erode": {}, "dilate": {}}
    model = None
    for tag, data_dir in SESSIONS:
        ts = time.time()
        h, I, V, base = session_setup(tag)
        gain, coh = h["signal_gain"], h["coherence_factor"]
        n = I.shape[0]
        H, W = I.shape[1], I.shape[2]
        PH, PW = (H + 15) // 16 * 16, (W + 15) // 16 * 16
        # C1: deployed masks (unfilled protocol, as published for hearts 1-2)
        means["C1"][tag] = session_mean_pmfr(base, I, V, gain, coh)
        # C2: session-global range
        s2 = np.asarray(I[::50]).ravel()
        s2 = s2[np.isfinite(s2)]
        rng2 = (float(np.percentile(s2, 1)), float(np.percentile(s2, 99)))
        # C3: calibration-session global range
        if model is None:
            model = ResUNet().to(dev)
            model.load_state_dict(torch.load(MODEL_H1, map_location=dev))
            model.eval()
        print(f"[{tag}] C2/C3 full-frame inference ({n} frames) ...", flush=True)
        masks2 = infer_session_alt(model, dev, I, rng2, PH, PW, H, W)
        masks3 = infer_session_alt(model, dev, I, CAL_R, PH, PW, H, W)
        means["C2"][tag] = session_mean_pmfr(masks2, I, V, gain, coh)
        means["C3"][tag] = session_mean_pmfr(masks3, I, V, gain, coh)
        del masks2, masks3
        # +/-1 px perturbation (deployed masks, unfilled protocol)
        ero = session_mean_pmfr([binary_erosion(m, iterations=1) for m in base],
                                I, V, gain, coh)
        dil = session_mean_pmfr([binary_dilation(m, iterations=1) for m in base],
                                I, V, gain, coh)
        means["erode"][tag] = ero
        means["dilate"][tag] = dil
        res["sessions"][tag] = {
            "C1": round(means["C1"][tag], 1), "C2": round(means["C2"][tag], 1),
            "C3": round(means["C3"][tag], 1),
            "erode": round(ero, 1), "dilate": round(dil, 1)}
        print(f"[{tag}] C1 {means['C1'][tag]:.1f} | C2 {means['C2'][tag]:.1f} | "
              f"C3 {means['C3'][tag]:.1f} | ero {ero:.1f} | dil {dil:.1f} "
              f"({time.time()-ts:.0f}s)", flush=True)
        del base

    def decl(key):
        t2, t6 = means[key]["T2"], means[key]["T6"]
        return round(100 * (t6 - t2) / t2, 1)

    res["decline_pct"] = {k: decl(k) for k in means}
    res["published_stride20_reference"] = {
        "C1": 22.0, "C2": 22.0, "C3": 22.9,
        "erode": 22.4, "dilate": 21.8, "baseline": 22.0}
    print("\nfull-frame declines:", res["decline_pct"])
    dst = os.path.join(PURE, "review_sensitivity_fullframe.json")
    json.dump(res, open(dst, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"-> {dst}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
