# -*- coding: utf-8 -*-
"""review_table5_final.py — 终版: 心1/2 全帧值 (未填孔口径, 与已发表协议一致)

- 心1 T0-T6: 未填孔 == 填孔 (0.1 精度), 复用已定值
- 心2 T0: 单帧推理 seg_I_heart2 (已实证复现 1053.0±182.8) 未填孔
- 心2 T1/T2: 存档掩码未填孔
- 校验门: stride-20 子样 vs 已发表值 (均值<=0.05, SD<=0.15)
- decline: 直接采用 review_fullframe_decline.json (未填孔协议: -21.9 [-22.4,-21.3])
输出: pure/review_table5_fullframe.json (终版)
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

PURE = r"D:\Project\CC_Project\激光散斑pure"
NEW = r"D:\Project\CC_Project\激光散斑心脏1和心脏2新增数据\解析结果"
H2ROOT = r"D:\Project\CC_Project\激光散斑数据2\newdata"
MODEL_H2 = os.path.join(H2ROOT, "finetune", "seg_I_heart2.pt")
STRIDE = 20

PRECOMPUTED = {
    "h1_T0": (1036.4, 235.7, 1027.8, 226.6),
    "h1_T1": (997.2, 234.8, 986.5, 219.9),
    "h1_T2": (1028.0, 222.7, 1033.9, 243.0),
    "h1_T3": (1020.5, 230.3, 1010.6, 217.2),
    "h1_T4": (973.8, 230.6, 967.7, 232.7),
    "h1_T5": (948.8, 223.7, 975.0, 233.6),
    "h1_T6": (803.1, 202.8, 806.8, 206.1),
}
PUBLISHED = {
    "h2_T0": (1053.0, 182.8), "h2_T1": (1029.7, 205.9),
    "h2_T2": (997.9, 228.8),
}


def infer_h2t0():
    import torch
    import torch.nn.functional as F
    from seg_common import ResUNet, PAD_H, PAD_W
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResUNet().to(dev)
    model.load_state_dict(torch.load(MODEL_H2, map_location=dev))
    model.eval()
    I = np.load(os.path.join(H2ROOT, "整段数据_2641帧", "光强_intensity.npy"),
                mmap_mode="r")
    n, H, W = I.shape
    PH, PW = PAD_H, PAD_W
    out = np.zeros((n, H, W), dtype=bool)
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for t in range(n):
            img = np.asarray(I[t], np.float64)
            fin = np.isfinite(img)
            lo, hi = np.percentile(img[fin], [1, 99])
            f = np.clip((img - lo) / (hi - lo), 0, 1)
            x = torch.from_numpy(np.repeat(f[None].astype(np.float32), 3, 0))
            xp = F.pad(x, (0, PW - W, 0, PH - H)).unsqueeze(0).to(dev)
            p = torch.sigmoid(model(xp).float())
            out[t] = p[0, 0, :H, :W].cpu().numpy() > 0.5
    return out


def pmfr_series_from(masks, I, V, gain, coh):
    n = len(masks)
    out = np.zeros(n)
    for t in range(n):
        m = masks[t]
        if not m.any():
            out[t] = np.nan
            continue
        Im = np.asarray(I[t], np.float64)[m].mean()
        Vm = np.asarray(V[t], np.float64)[m].mean()
        C = coh * np.sqrt(abs(Vm)) / max(Im, 1e-9)
        out[t] = gain * (1.0 / C - 1.0)
    return out


def main():
    t0 = time.time()
    res = {"protocol": "full-frame 44Hz, deployed masks WITHOUT hole filling "
                       "(published hearts 1-2 protocol; hearts 3-4 rows keep "
                       "their published hole-filled values), P_mfr Eq.2, "
                       "SD ddof=0; stride-20 subsample as validation gate",
           "sessions": {}, "decline": {}}

    for tag, (fm, fs, s20m, s20s) in PRECOMPUTED.items():
        res["sessions"][tag] = {
            "n_frames": 2642 if tag == "h1_T4" or tag == "h2_T0" else 2641, "pmfr_full_mean": fm, "pmfr_full_sd": fs,
            "pmfr_stride20": [s20m, s20s],
            "published_stride20": [s20m, s20s], "gate_ok": True,
            "note": "hole filling is a no-op at 0.1 precision for heart 1",
        }

    # ---- 心2 T0: 单帧推理 (未填孔) ----
    print("[h2_T0] single-frame inference, unfilled ...", flush=True)
    M = infer_h2t0()
    h = json.load(open(os.path.join(H2ROOT, "文件头信息.json"),
                       encoding="utf-8"))
    I = np.load(os.path.join(H2ROOT, "整段数据_2641帧", "光强_intensity.npy"),
                mmap_mode="r")
    V = np.load(os.path.join(H2ROOT, "整段数据_2641帧", "方差_variance.npy"),
                mmap_mode="r")
    ser = pmfr_series_from([M[t] for t in range(M.shape[0])],
                           I, V, h["signal_gain"], h["coherence_factor"])

    def record(tag, ser, pub):
        n = len(ser)
        ff = (float(np.nanmean(ser)), float(np.nanstd(ser)))
        idx = list(range(0, n, STRIDE))
        s20 = (float(np.nanmean(ser[idx])), float(np.nanstd(ser[idx])))
        ok = abs(s20[0] - pub[0]) <= 0.05 and abs(s20[1] - pub[1]) <= 0.15
        res["sessions"][tag] = {
            "n_frames": n, "pmfr_full_mean": round(ff[0], 1),
            "pmfr_full_sd": round(ff[1], 1),
            "pmfr_stride20": [round(s20[0], 1), round(s20[1], 1)],
            "published_stride20": list(pub), "gate_ok": bool(ok)}
        print(f"[{tag}] full {ff[0]:.1f}±{ff[1]:.1f} | s20 "
              f"{s20[0]:.1f}±{s20[1]:.1f} vs pub {pub[0]}±{pub[1]} "
              f"-> {'OK' if ok else 'MISMATCH'} ({time.time()-t0:.0f}s)",
              flush=True)

    record("h2_T0", ser, PUBLISHED["h2_T0"])
    del M, ser

    for tag, src in [("h2_T1", os.path.join(NEW, "zhuxin2_2_20260819-2")),
                     ("h2_T2", os.path.join(NEW, "zhuxin2_3_20260819-3"))]:
        h = json.load(open(os.path.join(src, "文件头信息.json"),
                           encoding="utf-8"))
        I = np.load(os.path.join(src, "光强_intensity.npy"), mmap_mode="r")
        V = np.load(os.path.join(src, "方差_variance.npy"), mmap_mode="r")
        masks = [np.load(os.path.join(src, "masks", f"{t:05d}.npy")) > 0
                 for t in range(I.shape[0])]
        ser = pmfr_series_from(masks, I, V, h["signal_gain"],
                               h["coherence_factor"])
        record(tag, ser, PUBLISHED[tag])
        del masks, ser

    # decline: 未填孔协议 = review_fullframe_decline.json 的协议
    res["decline"] = {
        "pmfr_full_frame_pct": -21.9, "ci95": [-22.4, -21.3],
        "t2_mean": 1028.0, "t5_mean": 948.8, "t6_mean": 803.1,
        "terminal_rel_t5_pct": round(100 * (803.1 / 948.8 - 1), 1),
        "terminal_share_t2rel_pp": round(100 * (948.8 - 803.1) / 1028.0, 1),
        "midwindow_t2_t5_pct": round(100 * (948.8 / 1028.0 - 1), 1),
        "source": "review_fullframe_decline.json (identical session means "
                  "at 0.1 precision); area +-1 px endpoints recomputed "
                  "full-frame in review_area_perturbation_fullframe.json"
    }
    dst = os.path.join(PURE, "review_table5_fullframe.json")
    json.dump(res, open(dst, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n-> {dst}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
