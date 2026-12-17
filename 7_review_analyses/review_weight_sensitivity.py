# -*- coding: utf-8 -*-
"""review_weight_sensitivity.py — R1.5: 归一化选择权重的敏感性

复刻 review_norm_causality_perturbation.py 的全段 45 帧评分,
额外转存原始 (cv, ncomp) 分量, 再对权重网格离线重打分:
  s_w = cv + w*(ncomp-1),  w in {0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16}
报告各权重下选择与 w=0.02 已发表选择的一致率 (10 会话 x 3 候选)。
输出: pure/review_weight_sensitivity.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import label as cc_label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_common import ResUNet

sys.stdout.reconfigure(encoding="utf-8")

PURE = r"D:\Project\CC_Project\激光散斑pure"
EXE = os.path.join(PURE, "DAT解析结果", "第三版执行")
NEW = r"D:\Project\CC_Project\激光散斑心脏1和心脏2新增数据\解析结果"
MODEL_H1 = os.path.join(EXE, "segmentation", "models", "seg_I_seed0.pt")
MODEL_H2 = r"D:\Project\CC_Project\激光散斑数据2\newdata\finetune\seg_I_heart2.pt"
ORIG_H1_I = os.path.join(PURE, "DAT解析结果", "整段数据_2641帧",
                         "光强_intensity.npy")
ORIG_H2_I = r"D:\Project\CC_Project\激光散斑数据2\newdata\整段数据_2641帧\光强_intensity.npy"
SESSIONS = [
    ("h1_T0", os.path.join(NEW, "zhuxin1_2_20260709-3", "光强_intensity.npy"),
     MODEL_H1, ORIG_H1_I),
    ("h1_T1", os.path.join(NEW, "zhuxin1_3_20260709-4", "光强_intensity.npy"),
     os.path.join(NEW, "zhuxin1_3_20260709-4", "finetune", "seg_I_T1.pt"), ORIG_H1_I),
    ("h1_T2", ORIG_H1_I, MODEL_H1, ORIG_H1_I),
    ("h1_T3", os.path.join(NEW, "zhuxin1_4_20260709-7use", "光强_intensity.npy"),
     MODEL_H1, ORIG_H1_I),
    ("h1_T4", os.path.join(NEW, "zhuxin1_5_20260709-10", "光强_intensity.npy"),
     MODEL_H1, ORIG_H1_I),
    ("h1_T5", os.path.join(NEW, "zhuxin1_6_20260709-12", "光强_intensity.npy"),
     MODEL_H1, ORIG_H1_I),
    ("h1_T6", os.path.join(NEW, "zhuxin1_7_20260709-13", "光强_intensity.npy"),
     MODEL_H1, ORIG_H1_I),
    ("h2_T0", ORIG_H2_I, MODEL_H2, ORIG_H2_I),
    ("h2_T1", os.path.join(NEW, "zhuxin2_2_20260819-2", "光强_intensity.npy"),
     MODEL_H2, ORIG_H2_I),
    ("h2_T2", os.path.join(NEW, "zhuxin2_3_20260819-3", "光强_intensity.npy"),
     MODEL_H2, ORIG_H2_I),
]
WEIGHTS = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16]


def fill10(m):
    from scipy.ndimage import label as _lab
    lab, n = _lab(~m)
    if n == 0:
        return m
    bd = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    out = m.copy()
    for i in range(1, n + 1):
        if i in bd:
            continue
        c = lab == i
        if c.sum() <= 10:
            out |= c
    return out


def ncomp8(m):
    _, n = cc_label(fill10(m), structure=np.ones((3, 3), int))
    return n


def infer(model, dev, img, rng, PH, PW):
    fin = np.isfinite(img)
    vals = img[fin] if fin.any() else img
    lo, hi = (np.percentile(vals, 1), np.percentile(vals, 99)) \
        if rng is None else rng
    f = np.clip((img - lo) / (hi - lo + 1e-9), 0, 1)
    H, W = img.shape
    x = np.zeros((1, 3, PH, PW), dtype=np.float32)
    x[0, :, :H, :W] = f[None]
    with torch.no_grad(), torch.amp.autocast("cuda"):
        p = torch.sigmoid(model(torch.from_numpy(x).to(dev)).float())
    return p[0, 0, :H, :W].cpu().numpy() > 0.5


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    CALS = {}
    for cp in (ORIG_H1_I, ORIG_H2_I):
        I_c = np.load(cp, mmap_mode="r")
        s = np.asarray(I_c[::50]).ravel()
        s = s[np.isfinite(s)]
        CALS[cp] = (float(np.percentile(s, 1)), float(np.percentile(s, 99)))

    out = {"protocol": "s_w = cv(area) + w*(mean_ncomp-1); 45 sampled frames "
                       "per candidate; <=10-px hole filling before component "
                       "counting; heart-1 T1 uses the deployed fine-tuned "
                       "model seg_I_T1.pt; w=0.02 = deployed selection",
           "weights": WEIGHTS, "sessions": {}}
    agree_cnt = {w: 0 for w in WEIGHTS}
    n_sessions = 0
    for name, ipath, mpath, cal_np in SESSIONS:
        model = ResUNet().to(dev)
        model.load_state_dict(torch.load(mpath, map_location=dev))
        model.eval()
        I = np.load(ipath, mmap_mode="r")
        n, H, W = I.shape
        PH, PW = (H + 15) // 16 * 16, (W + 15) // 16 * 16
        s2 = np.asarray(I[::50]).ravel()
        s2 = s2[np.isfinite(s2)]
        self_rng = (float(np.percentile(s2, 1)), float(np.percentile(s2, 99)))
        idx_full = np.linspace(0, n - 1, 45).astype(int)
        CAL_R = CALS[cal_np]
        comps = {}
        for cname, rng in [("C1", None), ("C2", self_rng), ("C3", CAL_R)]:
            ar, cp = [], []
            for t in idx_full:
                m = infer(model, dev, np.asarray(I[t], np.float64), rng, PH, PW)
                ar.append(m.sum())
                cp.append(ncomp8(m))
            a = np.array(ar, float)
            comps[cname] = {
                "cv_area": round(float(a.std() / max(a.mean(), 1)), 4),
                "mean_ncomp": round(float(np.mean(cp)), 3),
                "area_mean": round(float(a.mean()), 1),
                "area_cv_pct": round(float(100 * a.std() / max(a.mean(), 1)), 2),
            }
        # 各权重下的选择
        sel_by_w = {}
        for w in WEIGHTS:
            sc = {c: comps[c]["cv_area"] + w * (comps[c]["mean_ncomp"] - 1)
                  for c in comps}
            sel_by_w[w] = min(sc, key=sc.get)
        sel_pub = sel_by_w[0.02]
        agree = {w: (sel_by_w[w] == sel_pub) for w in WEIGHTS}
        for w in WEIGHTS:
            agree_cnt[w] += agree[w]
        n_sessions += 1
        out["sessions"][name] = {
            "components": comps, "selected_by_weight": sel_by_w,
            "published(w=0.02)": sel_pub, "agrees": agree}
        print(f"[{name}] w=0.02 -> {sel_pub} | agrees over grid: "
              f"{agree} ({time.time()-t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()

    out["summary"] = {
        "n_sessions": n_sessions,
        "n_cases": n_sessions * 3,
        "agreement_with_published": {str(w): agree_cnt[w] for w in WEIGHTS},
    }
    dst = os.path.join(PURE, "review_weight_sensitivity.json")
    json.dump(out, open(dst, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsummary:", out["summary"])
    print(f"-> {dst}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
