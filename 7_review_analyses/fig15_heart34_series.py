# -*- coding: utf-8 -*-
"""fig15_heart34_series.py — 修订新增图: 心3/心4 标定后指标时序 (前5s, 220帧)
仿 fig8_geometry_heart2 (带状几何) + fig9_perfusion_heart2 风格:
  (A) 心3 A(t)/l(t)/d̄(t) 归一化带状  (B) 心3 P_mfr(t)
  (C) 心4 A(t)/l(t)/d̄(t) 归一化带状  (D) 心4 P_mfr(t)
数据: 指标_zhuxin3_1.csv / 指标_zhuxin4_2.csv (全帧, 44fps)
输出: CoroLSCI_EN_clean/figures/fig15_heart34_series.pdf
"""
import csv
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 8

BASE = r"D:\Project\CC_Project\激光散斑心脏3和心脏4新增数据"
FIG = r"E:\2026年论文\激光散斑的ieee access\CoroLSCI_EN_clean\figures"
FPS = 44.0
N = 220  # 前 5 s


def load(path, full_for_fft=True):
    rows_all = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    rows = rows_all[:N]
    t = np.array([float(r["time_s"]) for r in rows])
    area = np.array([float(r["area_mm2"]) for r in rows])
    skel = np.array([float(r["skel_mm"]) for r in rows])
    diam = np.array([float(r["mean_d_mm"]) for r in rows])
    pmfr = np.array([float(r["pmfr"]) for r in rows])
    area_f = np.array([float(r["area_mm2"]) for r in rows_all])
    pmfr_f = np.array([float(r["pmfr"]) for r in rows_all])
    return t, area, skel, diam, pmfr, area_f, pmfr_f


def dom_freq(sig, dt=1.0 / FPS):
    s = sig - np.nanmean(sig)
    f = np.abs(np.fft.rfft(s * np.hanning(len(s))))
    fr = np.fft.rfftfreq(len(s), dt)
    return fr[np.argmax(f[1:]) + 1]


fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.0), dpi=300,
                         constrained_layout=True)
panels = [
    (0, "zhuxin3_new", "指标_zhuxin3_1.csv", "Heart 3 (session S1)", "A"),
    (1, "zhuxin4_new", "指标_zhuxin4_2.csv", "Heart 4 (session S2)", "C"),
]
for r, root, csvname, title, _ in panels:
    t, area, skel, diam, pmfr, area_f, pmfr_f = load(
        os.path.join(BASE, root, csvname))
    # 左: 几何带状 (各指标按自身均值归一, 上下平移分带)
    ax = axes[r, 0]
    bands = [(area, "Area", "#1f77b4"), (skel, "Skeleton", "#2ca02c"),
             (diam, r"$\bar d$", "#d62728")]
    for k, (sig, nm, c) in enumerate(bands):
        z = (sig / np.nanmean(sig) - 1) * 100
        ax.plot(t, z + 30 * (2 - k), lw=0.7, color=c, label=nm)
    ax.set_title(f"({chr(65 + 2 * r)}) {title}: geometry", fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Deviation from session mean (%)")
    ax.set_yticks([0, 30, 60])
    ax.set_yticklabels([r"$\bar d$", "Skeleton", "Area"])
    ax.legend(fontsize=6, loc="upper right", ncol=3,
              handlelength=1.0, columnspacing=0.8)
    # 右: P_mfr
    ax = axes[r, 1]
    ax.plot(t, pmfr, lw=0.7, color="#8c564b")
    plabel = "$P_{\\mathrm{mfr}}$"
    ax.set_title(f"({chr(66 + 2 * r)}) {title}: " + plabel, fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$P_{\\mathrm{mfr}}$ (a.u.)")
    fq = dom_freq(area_f)
    fp = dom_freq(pmfr_f)
    ax.text(0.98, 0.05,
            f"full-session FFT peak: {fq:.2f} Hz ({fq * 60:.0f} bpm)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    print(f"{title}: area FFT {fq:.3f} Hz | pmfr FFT {dom_freq(pmfr):.3f} Hz | "
          f"P_mfr {np.nanmean(pmfr):.0f}±{np.nanstd(pmfr):.0f} a.u.")
    for ax_ in axes[r]:
        ax_.grid(alpha=0.25, lw=0.4)
        ax_.set_xlim(0, t[-1])
out = os.path.join(FIG, "fig15_heart34_series.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(r"E:\2026年论文\月报_十月" + chr(92) + "fig15_heart34_series.png", dpi=200, bbox_inches="tight")  # 月报PNG
print("->", out)
