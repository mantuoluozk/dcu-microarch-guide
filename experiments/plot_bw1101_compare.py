import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import pathlib
out_dir = str(pathlib.Path(__file__).resolve().parent.parent / "docs" / "public" / "data" / "bw1101-20261230" / "figures")
os.makedirs(out_dir, exist_ok=True)

c_bw100 = "#4f6bed"
c_bw1101 = "#0d9488"

# Figure 1: BW100 (gfx936) vs BW1101 (gfx938) Core Compute & Bandwidth Anchors
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
fig.patch.set_facecolor("white")

# Left: Compute (TFLOPS / TOPS)
labels_c = [
    "FP16 GEMM\n(rocBLAS 4096³)",
    "Triton GEMM\n(4096³ 最优)",
    "INT8 W8A8\n(lightop 4096³)",
    "MoE Masked\n(2048 tok)",
    "FA2 Prefill\n(S=8192)",
    "原生 FP8 MMAC\n(16×16×32 峰值)",
]
v100_c = [260.18, 130.79, 464.92, 160.8, 114.15, 0.0]
v1101_c = [308.80, 143.63, 476.40, 200.5, 196.82, 642.81]
x = np.arange(len(labels_c))
w = 0.36
b1 = ax1.bar(x - w / 2, v100_c, w, label="BW100 (gfx936 · 64 CU)", color=c_bw100, alpha=0.9)
b2 = ax1.bar(x + w / 2, v1101_c, w, label="BW1101 (gfx938 · 64 CU)", color=c_bw1101, alpha=0.9)
for bar, val in zip(b1, v100_c):
    txt = "不支持" if val == 0 else f"{val:.0f}"
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 12, txt, ha="center", va="bottom", fontsize=8.5, color="#334155")
for bar, val in zip(b2, v1101_c):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f766e")
ax1.set_xticks(x)
ax1.set_xticklabels(labels_c, fontsize=8.8)
ax1.set_ylabel("算力 (TFLOPS / TOPS)")
ax1.set_title("计算与推理算力对比（同 DTK 26.04.1）", fontsize=11.5, fontweight="bold", pad=10)
ax1.set_ylim(0, 720)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.legend(frameon=False, fontsize=9, loc="upper left")

# Right: Bandwidth (GB/s)
labels_b = [
    "E01 float4\n拷贝带宽",
    "Decode B=1\n4096×4096",
    "Decode B=16\n4096×4096",
    "Decode B=16\n12288×4096",
]
v100_b = [1367.0, 1081.0, 1067.8, 1227.8]
v1101_b = [1798.0, 1368.1, 1351.9, 1490.4]
x2 = np.arange(len(labels_b))
b3 = ax2.bar(x2 - w / 2, v100_b, w, label="BW100 (gfx936)", color=c_bw100, alpha=0.9)
b4 = ax2.bar(x2 + w / 2, v1101_b, w, label="BW1101 (gfx938)", color=c_bw1101, alpha=0.9)
for bar, val in zip(b3, v100_b):
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 28, f"{val:.0f}", ha="center", va="bottom", fontsize=8.8, color="#334155")
for bar, val, old in zip(b4, v1101_b, v100_b):
    gain = (val / old - 1) * 100
    ax2.text(bar.get_x() + bar.get_width() / 2, val + 28, f"{val:.0f}\n(+{gain:.0f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f766e")
ax2.set_xticks(x2)
ax2.set_xticklabels(labels_b, fontsize=9)
ax2.set_ylabel("有效带宽 (GB/s)")
ax2.set_title("显存拷贝与 Decode 窄矩阵带宽对比", fontsize=11.5, fontweight="bold", pad=10)
ax2.set_ylim(0, 2100)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.legend(frameon=False, fontsize=9, loc="upper right")

fig.tight_layout()
fig.savefig(os.path.join(out_dir, "bw100-vs-bw1101-overview.png"), dpi=160)
plt.close(fig)

# Figure 2: BW100 PCIe vs BW1101 HSW RCCL AllReduce (TP=2/4/8)
sizes_kb = [8, 32, 64, 128, 512, 2048, 8192, 32768, 65536]
size_labels = ["8K", "32K", "64K", "128K", "512K", "2M", "8M", "32M", "64M"]
bw100_tp2_bw = [0.12, 0.48, 0.97, 1.94, 7.53, 20.55, 36.06, 43.45, 45.52]
bw100_tp8_bw = [0.16, 0.67, 1.33, 2.71, 6.70, 17.72, 36.23, 45.87, 47.49]
bw1101_tp2_bw = [0.15, 0.61, 1.16, 2.42, 9.20, 33.57, 76.26, 106.00, 111.28]
bw1101_tp4_bw = [0.21, 0.90, 1.69, 3.49, 13.53, 33.59, 83.95, 111.50, 115.67]
bw1101_tp8_bw = [0.19, 0.74, 1.33, 2.74, 10.61, 24.32, 67.06, 108.50, 116.11]

bw100_tp2_lat = [67.64, 67.59, 67.33, 67.61, 69.61, 102.04, 232.66, 772.32, 1474.22]
bw100_tp8_lat = [87.19, 85.69, 86.22, 84.52, 136.91, 207.07, 405.17, 1280.24, 2472.94]
bw1101_tp2_lat = [53.75, 53.33, 56.35, 54.18, 57.01, 62.46, 110.00, 316.55, 603.05]
bw1101_tp8_lat = [76.36, 77.86, 86.15, 83.64, 86.50, 150.91, 218.90, 541.19, 1011.47]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=160)
fig.patch.set_facecolor("white")
xi = np.arange(len(size_labels))

ax1.plot(xi, bw1101_tp8_bw, "o-", color="#0d9488", linewidth=2.3, label="BW1101 HSW TP=8 (峰值 116.1 GB/s)")
ax1.plot(xi, bw1101_tp4_bw, "s--", color="#14b8a6", linewidth=1.8, label="BW1101 HSW TP=4 (峰值 115.7 GB/s)")
ax1.plot(xi, bw1101_tp2_bw, "^:", color="#0f766e", linewidth=1.8, label="BW1101 HSW TP=2 (峰值 111.3 GB/s)")
ax1.plot(xi, bw100_tp8_bw, "o-", color="#6366f1", linewidth=2.0, alpha=0.8, label="BW100 PCIe TP=8 (峰值 47.5 GB/s)")
ax1.plot(xi, bw100_tp2_bw, "^--", color="#94a3b8", linewidth=1.8, label="BW100 PCIe TP=2 (峰值 45.5 GB/s)")
ax1.set_xticks(xi)
ax1.set_xticklabels(size_labels, fontsize=9)
ax1.set_xlabel("AllReduce 消息大小（BF16）")
ax1.set_ylabel("总线带宽 Bus BW (GB/s)")
ax1.set_title("RCCL AllReduce 总线带宽：BW1101 HSW vs BW100 PCIe（2.45×）", fontsize=11, fontweight="bold")
ax1.set_ylim(0, 132)
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(frameon=False, fontsize=8.5, loc="upper left")

ax2.plot(xi, bw100_tp8_lat, "o-", color="#6366f1", linewidth=2.0, alpha=0.85, label="BW100 PCIe TP=8")
ax2.plot(xi, bw100_tp2_lat, "^--", color="#94a3b8", linewidth=1.8, label="BW100 PCIe TP=2")
ax2.plot(xi, bw1101_tp8_lat, "o-", color="#0d9488", linewidth=2.3, label="BW1101 HSW TP=8")
ax2.plot(xi, bw1101_tp2_lat, "^--", color="#0f766e", linewidth=2.0, label="BW1101 HSW TP=2")
ax2.set_yscale("log")
ax2.set_xticks(xi)
ax2.set_xticklabels(size_labels, fontsize=9)
ax2.set_xlabel("AllReduce 消息大小（BF16）")
ax2.set_ylabel("单次 AllReduce 中位数延迟 (µs，对数坐标)")
ax2.set_title("RCCL AllReduce 延迟对比：小消息受限于同步、大消息快 2.45×", fontsize=11, fontweight="bold")
ax2.grid(True, which="both", linestyle="--", alpha=0.3)
ax2.legend(frameon=False, fontsize=8.8, loc="upper left")

fig.tight_layout()
fig.savefig(os.path.join(out_dir, "bw100-pcie-vs-bw1101-hsw-rccl.png"), dpi=160)
plt.close(fig)
print("Charts generated successfully in", out_dir)
