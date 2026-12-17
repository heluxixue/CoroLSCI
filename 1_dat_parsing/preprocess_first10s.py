"""preprocess_first10s.py -- Preprocessing for the first 10 s

Per-frame percentile normalization and quality checks for the first-10s
development segment (0-439).
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal as signal
import scipy.ndimage as ndimage

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NPY_DIR = os.path.join(SCRIPT_DIR, "DAT解析结果", "整段数据_2641帧")
OUT_DIR = os.path.join(SCRIPT_DIR, "DAT解析结果", "前10s预处理")
os.makedirs(OUT_DIR, exist_ok=True)

SRC_FPS = 44.0
DURATION_SEC = 10.0
FRAMES = int(DURATION_SEC * SRC_FPS)  # 440
H, W = 647, 549

# ============================================================
# 1. load before 10 s data
# ============================================================
print("1. Loading the first 10 s of NPY data...")
variance = np.load(os.path.join(NPY_DIR, "方差_variance.npy"), mmap_mode="r")[:FRAMES]
intensity = np.load(os.path.join(NPY_DIR, "光强_intensity.npy"), mmap_mode="r")[:FRAMES]
contrast = np.load(os.path.join(NPY_DIR, "散斑对比度_contrast.npy"), mmap_mode="r")[:FRAMES]
perfusion = np.load(os.path.join(NPY_DIR, "灌注_perfusion.npy"), mmap_mode="r")[:FRAMES]
print(f"   形状: I{intensity.shape} V{variance.shape} C{contrast.shape} P{perfusion.shape}")

# ============================================================
# 2. Heart-region mask (from the Intensity stack)
# ============================================================
print("2. Building the heart-region mask...")
# use No. one frame image Otsu value segmentation before
from skimage.filters import threshold_otsu

intensity_mean = np.mean(intensity, axis=0)
thresh = threshold_otsu(intensity_mean)
heart_mask = intensity_mean > thresh
#
heart_mask = ndimage.binary_opening(heart_mask, structure=np.ones((5, 5)))
heart_mask = ndimage.binary_closing(heart_mask, structure=np.ones((7, 7)))
# most large connected component
labels, n = ndimage.label(heart_mask)
if n > 0:
    sizes = ndimage.sum(np.ones_like(labels), labels, range(1, n + 1))
    heart_mask = labels == (np.argmax(sizes) + 1)
f"    Heart-region pixel share: {heart_mask.mean() * 100:.1f}%"

# ============================================================
# 3. Normalization of the three structural modalities (planning section 4.2)
# Intensity / Variance / Contrast each self truncate + percentile normalization
# ============================================================
print("3. Independent normalization of the three structural modalities...")

norm_params = {}

def compute_norm_params(data_3d, mask, name, clip_percentile=(0.5, 99.5)):
    """ truncate + min-max normalization parameters """
    # in heart region inside statistics
    masked_vals = data_3d[:, mask]
    lo = float(np.percentile(masked_vals, clip_percentile[0]))
    hi = float(np.percentile(masked_vals, clip_percentile[1]))
    if hi <= lo:
        hi = lo + 1.0
    params = {
        "clip_low": lo,
        "clip_high": hi,
        "method": f"clip_p{clip_percentile[0]}_p{clip_percentile[1]}_then_minmax",
        "value_range": [lo, hi],
    }
    print(f"   {name}: clip [{lo:.4f}, {hi:.4f}], then → [0, 1]")
    return params

def apply_norm(data_3d, params):
    clipped = np.clip(data_3d, params["clip_low"], params["clip_high"])
    return (clipped - params["clip_low"]) / (params["clip_high"] - params["clip_low"])

# Intensity normalization
norm_params["intensity"] = compute_norm_params(intensity, heart_mask, "Intensity")
intensity_norm = apply_norm(intensity, norm_params["intensity"])

# Variance normalization
norm_params["variance"] = compute_norm_params(variance, heart_mask, "Variance")
variance_norm = apply_norm(variance, norm_params["variance"])

# Contrast normalization
norm_params["contrast"] = compute_norm_params(contrast, heart_mask, "Contrast")
contrast_norm = apply_norm(contrast, norm_params["contrast"])

# Perfusion: raw values kept, not normalized (planning section 3.2)
print("   Perfusion: raw quantitative values kept, not normalized")

# ============================================================
# 4. Cardiac cycle (planning section 4.3)
# Intensity modality frame between ， motion signal no.
# ============================================================
print("4. Cardiac-cycle detection...")

# 4.1 compute heart region per-frame motion signal no.
# make use Intensity heart region frame between MSE as
motion_signal = np.zeros(FRAMES)
for t in range(1, FRAMES):
    diff = intensity_norm[t, heart_mask] - intensity_norm[t - 1, heart_mask]
    motion_signal[t] = float(np.mean(diff ** 2))
motion_signal[0] = motion_signal[1]

# 4.2 smoothing motion signal no.
motion_smooth = ndimage.gaussian_filter1d(motion_signal, sigma=2.0)

# 4.3 self heart rate cycle
# value
motion_detrend = motion_smooth - np.mean(motion_smooth)
# self
acf = np.correlate(motion_detrend, motion_detrend, mode="full")
acf = acf[acf.size // 2:]  #  take
acf /= acf[0]  # normalization

# First value (excluded)
min_period_samples = int(0.3 * SRC_FPS)   # most small heart rate ≈ 200 bpm → 0.3s
max_period_samples = int(2.0 * SRC_FPS)   # most large heart rate ≈ 30 bpm → 2.0s
search_range = slice(min_period_samples, min(max_period_samples, FRAMES - 1))
peaks, properties = signal.find_peaks(acf[search_range], height=0.1, distance=min_period_samples)
if len(peaks) > 0:
    best_peak = peaks[np.argmax(properties["peak_heights"])]
    cycle_length_samples = best_peak + min_period_samples
    heart_rate_bpm = 60 * SRC_FPS / cycle_length_samples
else:
    # fallback: default ~1 s cycle
    cycle_length_samples = int(SRC_FPS)
    heart_rate_bpm = 60 * SRC_FPS / cycle_length_samples
    print("   [WARNING] No significant cycle peak detected; using the default 1 s period")

f"    Estimated cardiac cycle: {cycle_length_samples} frames ({cycle_length_samples / SRC_FPS:.3f} s)"
f"    Estimated heart rate: {heart_rate_bpm:.1f} bpm"

# 4.4 Cycle boundaries (end diastole = local minima)
# with motion signal no. local most small value as cycle border boundary
min_distance = int(cycle_length_samples * 0.6)  # most small between distance
minima_idx, _ = signal.find_peaks(-motion_smooth, distance=min_distance, prominence=0.05 * np.std(motion_smooth))

# cycle /phase
cycle_labels = np.full(FRAMES, -1, dtype=int)
phase_labels = np.zeros(FRAMES, dtype=float)

if len(minima_idx) >= 2:
    for c in range(len(minima_idx) - 1):
        start, end = minima_idx[c], minima_idx[c + 1]
        cycle_labels[start:end] = c
        # phase normalization [0, 1)，0 = end-diastole
        for t in range(start, end):
            phase_labels[t] = (t - start) / (end - start)
    # place most after one not cycle
    cycle_labels[minima_idx[-1]:] = len(minima_idx) - 1
    for t in range(minima_idx[-1], FRAMES):
        phase_labels[t] = (t - minima_idx[-1]) / (FRAMES - minima_idx[-1])
    num_cycles = len(minima_idx) - 1
else:
    # fallback: partial cycles
    num_cycles = max(1, int(FRAMES / cycle_length_samples))
    for c in range(num_cycles):
        start = int(c * FRAMES / num_cycles)
        end = int((c + 1) * FRAMES / num_cycles)
        cycle_labels[start:end] = c
        for t in range(start, end):
            phase_labels[t] = (t - start) / (end - start)
    print("   [WARNING] Too few cycle boundaries detected; using uniform division")

f"    Detected {num_cycles} cardiac cycles"

# ============================================================
# 5. save results
# ============================================================
print("5. Saving results...")

# 5.1 normalization after four modality NPZ
np.savez_compressed(
    os.path.join(OUT_DIR, "前10s_四模态.npz"),
    intensity=intensity_norm.astype(np.float32),
    variance=variance_norm.astype(np.float32),
    contrast=contrast_norm.astype(np.float32),
    perfusion=perfusion.astype(np.float32),       # raw value
    intensity_raw=intensity.astype(np.float64),    #  raw this
    variance_raw=variance.astype(np.float64),
    contrast_raw=contrast.astype(np.float64),
)

# 5.2 normalization parameters
norm_params["heart_mask_pixel_count"] = int(heart_mask.sum())
norm_params["heart_mask_ratio"] = float(heart_mask.mean())
norm_params["source_fps"] = SRC_FPS
norm_params["duration_seconds"] = DURATION_SEC
norm_params["total_frames"] = FRAMES
with open(os.path.join(OUT_DIR, "前10s_归一化参数.json"), "w", encoding="utf-8") as f:
    json.dump(norm_params, f, ensure_ascii=False, indent=2)

# 5.3 cardiac cycle CSV
import csv
csv_path = os.path.join(OUT_DIR, "前10s_心动周期.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["帧号", "时间_秒", "运动信号", "心动周期", "归一化相位", "周期内帧号"])
    for t in range(FRAMES):
        w.writerow([
            t,
            f"{t / SRC_FPS:.4f}",
            f"{motion_smooth[t]:.8f}",
            cycle_labels[t],
            f"{phase_labels[t]:.4f}",
            int(phase_labels[t] * (cycle_length_samples if cycle_labels[t] >= 0 else 0)),
        ])
print(f"   CSV: {csv_path}")

# 5.4 save heart Mask
np.save(os.path.join(OUT_DIR, "心脏区域_mask.npy"), heart_mask)

# ============================================================
# 6. generate preprocessing report image
# ============================================================
print("6. Generating the preprocessing report figure...")

fig = plt.figure(figsize=(16, 12))

# A. Left: heart-region mask
ax_a = fig.add_subplot(3, 3, 1)
ax_a.imshow(intensity_mean, cmap="gray")
ax_a.contour(heart_mask, colors="#00ff00", linewidths=0.8)
ax_a.set_title("Heart-region mask (green contour)")
ax_a.set_xlabel("X"); ax_a.set_ylabel("Y")

# B. Middle: Intensity before/after normalization (one frame)
ax_b = fig.add_subplot(3, 3, 2)
frame_show = 220  # No. 5 s
ax_b.hist(intensity[frame_show, heart_mask].ravel(), bins=100, alpha=0.6,
          label="raw", color="gray")
ax_b.hist(intensity_norm[frame_show, heart_mask].ravel() * 100, bins=100, alpha=0.6,
          label="normalized (x100)", color="blue")
ax_b.set_title(f"Intensity before/after normalization (frame {frame_show}, 5.0 s)")
ax_b.legend(); ax_b.set_xlabel("Value")

# C. Right: the three structural modalities after normalization (same frame)
for idx, (data, name, cmap) in enumerate([
    (intensity_norm, "Intensity", "gray"),
    (variance_norm, "Variance", "coolwarm"),
    (contrast_norm, "Contrast", "coolwarm"),
]):
    ax = fig.add_subplot(3, 3, 3 + idx)
    ax.imshow(data[frame_show], cmap=cmap, origin="upper")
    ax.set_title(f"{name} after normalization")
    ax.set_xlabel("X"); ax.set_ylabel("Y")

# D. Left-bottom: motion signal and cycle boundaries
ax_d = fig.add_subplot(3, 1, 2)
time_axis = np.arange(FRAMES) / SRC_FPS
ax_d.plot(time_axis, motion_smooth, color="#333333", linewidth=1.0, label="Intensity motion signal (inter-frame MSE)")
if len(minima_idx) >= 2:
    for m in minima_idx:
        ax_d.axvline(m / SRC_FPS, color="#d62728", alpha=0.5, linewidth=1.0, linestyle="--")
ax_d.set_ylabel("Motion amplitude")
ax_d.set_title("Cardiac-cycle detection (red dashed lines = cycle boundaries / end diastole)")
ax_d.legend(loc="upper right")
ax_d.grid(alpha=0.25)

# E. Bottom: four modalities after normalization
frame_indices = [0, 110, 220, 330, 439]  # 0s, 2.5s, 5s, 7.5s, 10s
for col, fi in enumerate(frame_indices):
    # Intensity (row 1)
    ax = fig.add_subplot(4, 5, 0 * 5 + col + 1)
    ax.imshow(intensity_norm[fi], cmap="gray", origin="upper")
    if col == 0: ax.set_ylabel("Intensity")
    ax.set_title(f"{fi/SRC_FPS:.1f}s"); ax.set_xticks([]); ax.set_yticks([])
    # Variance (row 2)
    ax = fig.add_subplot(4, 5, 1 * 5 + col + 1)
    ax.imshow(variance_norm[fi], cmap="coolwarm", origin="upper")
    if col == 0: ax.set_ylabel("Variance")
    ax.set_xticks([]); ax.set_yticks([])
    # Contrast (row 3)
    ax = fig.add_subplot(4, 5, 2 * 5 + col + 1)
    ax.imshow(contrast_norm[fi], cmap="coolwarm", origin="upper")
    if col == 0: ax.set_ylabel("Contrast")
    ax.set_xticks([]); ax.set_yticks([])
    # Perfusion (row 4, raw value ，turbo)
    ax = fig.add_subplot(4, 5, 3 * 5 + col + 1)
    im = ax.imshow(perfusion[fi], cmap="turbo", vmin=0, vmax=1600, origin="upper")
    if col == 0: ax.set_ylabel("Perfusion")
    ax.set_xticks([]); ax.set_yticks([])

fig.suptitle(
    f"First-10 s preprocessing report | frame rate {SRC_FPS} Hz | "
    f"cardiac cycle ~{cycle_length_samples / SRC_FPS:.2f}s | heart rate ~{heart_rate_bpm:.0f} bpm",
    fontsize=14, y=1.01,
)
fig.tight_layout()
report_path = os.path.join(OUT_DIR, "前10s_预处理报告.png")
fig.savefig(report_path, dpi=180, bbox_inches="tight")
plt.close(fig)
f"    Report figure: {report_path}"

print("\n===== Preprocessing complete =====")
f"Output directory: {OUT_DIR}"
f"  first10s_four_modalities.npz   -> normalized I/V/C + raw P + raw copies"
f"  first10s_normalization.json    -> clipping/normalization parameters (reproducible)"
f"  first10s_cardiac_cycles.csv    -> per-frame cycle/phase labels"
f"  heart_region_mask.npy          -> valid heart region"
f"  first10s_preprocess_report.png -> combined visualization"
