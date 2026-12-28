"""Render 5 BW100 LLM-inference & collective figures matching plot_bw100_baseline.py style.

All numbers match the verified BW100 (gfx936, DTK 26.04.1) records in:
- docs/labs/lab10-triton-gemm-tuning.md
- docs/llm-opt/01-framework-profiling.md
- docs/llm-opt/02-gemm-and-moe.md
- docs/llm-opt/03-attention-kvcache.md
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import font_manager, pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "docs/public/data/bw100-20261225/figures"

BLUE = "#1d4ed8"
TEAL = "#0f766e"
SLATE = "#64748b"
AMBER = "#a04c09"
LIGHT_SLATE = "#cbd5e1"
GRID = "#e2e8f0"


def finish(figure, output, name):
    figure.savefig(output / name, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(figure)


def plot_e10_infer_gemm(output):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), layout="constrained")

    # Left: Prefill 2048x4096x4096 (TFLOPS)
    p_labels = [
        "Triton 128×128×32 (s=1)",
        "Triton 128×128×64 (s=2)",
        "Triton 128×256×64 (8w, s=2)",
        "rocBLAS FP16",
    ]
    p_vals = [90.38, 126.98, 129.99, 259.30]
    p_colors = [SLATE, TEAL, BLUE, AMBER]
    bars = ax1.barh(p_labels, p_vals, height=0.58, color=p_colors)
    ax1.bar_label(bars, labels=[f"{v:.2f}" for v in p_vals], padding=5, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 315)
    ax1.set_xlabel("实测算力 (TFLOPS，越高越好)")
    ax1.set_title("Prefill 2048×4096×4096 (Compute-bound)", loc="left", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", color=GRID)
    ax1.set_axisbelow(True)

    # Right: Decode 16x4096x4096 (us)
    d_labels = [
        "Triton 128×128×32\n(32块, 半卡空转)",
        "Triton 16×64×64\n(SK=8 两段总计)",
        "Triton 16×64×64\n(SK=1, 64块)",
        "SK=8 仅第一阶段主核\n(hipprof PMC)",
        "rocBLAS FP16",
    ]
    d_vals = [173.1, 86.3, 82.9, 45.8, 31.7]
    d_colors = [SLATE, AMBER, TEAL, "#3b82f6", BLUE]
    bars2 = ax2.barh(d_labels, d_vals, height=0.58, color=d_colors)
    ax2.bar_label(bars2, labels=[f"{v:.1f} µs" for v in d_vals], padding=5, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 222)
    ax2.set_xlabel("耗时 (µs，越低越好)")
    ax2.set_title("Decode 16×4096×4096 (Memory-bound)", loc="left", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", color=GRID)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", labelsize=9.2)

    finish(fig, output, "e10-infer-gemm.png")


def plot_sglang_hipgraph_hotspot(output):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), layout="constrained")

    # Left: Qwen3-8B Decode TPOT (ms) Graph OFF vs ON
    batches = ["B=1", "B=8", "B=16"]
    off_ms = [31.98, 33.74, 38.80]
    on_ms = [22.06, 19.33, 19.89]
    speedups = ["1.45×", "1.75×", "1.95×"]
    x = np.arange(len(batches))
    w = 0.34
    b1 = ax1.bar(x - w / 2, off_ms, w, label="Graph OFF", color=SLATE)
    b2 = ax1.bar(x + w / 2, on_ms, w, label="Graph ON", color=BLUE)
    ax1.bar_label(b1, labels=[f"{v:.2f}" for v in off_ms], padding=3, fontsize=9)
    ax1.bar_label(b2, labels=[f"{v:.2f}" for v in on_ms], padding=3, fontsize=9)
    for i, sp in enumerate(speedups):
        ax1.annotate(
            sp,
            xy=(x[i] + w / 2, on_ms[i]),
            xytext=(x[i], max(off_ms[i], on_ms[i]) + 5.0),
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=TEAL,
        )
    ax1.set_xticks(x, batches)
    ax1.set_ylim(0, 52.5)
    ax1.set_ylabel("Decode TPOT (ms，越低越好)")
    ax1.set_title("Qwen3-8B · HIP Graph 收益 (512+64)", loc="left", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", color=GRID)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=9.2)

    # Right: B=16 GPU Busy Ratio vs Host Dispatch Bubble
    labels = [
        "Qwen3-8B Prefill\n(1,171 calls)",
        "Qwen3.6 MoE Prefill\n(2,083 calls)",
        "Qwen3-8B Decode\nGraph OFF (928 calls)",
        "Qwen3.6 MoE Decode\nGraph OFF (1,474 calls)",
    ]
    busy = np.array([98.7, 97.4, 34.2, 12.2])
    bubble = 100.0 - busy
    y = np.arange(len(labels))
    ax2.barh(y, busy, height=0.56, label="GPU 计算忙碌 (%)", color=TEAL)
    ax2.barh(y, bubble, left=busy, height=0.56, label="Host 派发气泡 (%)", color=LIGHT_SLATE)
    for i in range(len(labels)):
        if busy[i] >= 25:
            ax2.text(busy[i] / 2, y[i], f"{busy[i]:.1f}%", va="center", ha="center", color="white", fontsize=9.5, fontweight="bold")
        else:
            ax2.text(busy[i] + 2.0, y[i], f"{busy[i]:.1f}%", va="center", ha="left", color=TEAL, fontsize=9.5, fontweight="bold")
        if bubble[i] >= 18:
            ax2.text(busy[i] + bubble[i] / 2 + (8 if busy[i] < 25 else 0), y[i], f"{bubble[i]:.1f}%", va="center", ha="center", color="#334155", fontsize=9)
    ax2.set_yticks(y, labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("占墙钟跨度比例 (%)")
    ax2.set_title("B=16 · GPU 忙碌率 vs 派发气泡", loc="left", fontsize=11.5, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=9.2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=False, fontsize=9.2)

    finish(fig, output, "sglang-hipgraph-hotspot.png")


def plot_rccl_allreduce_pcie(output):
    sizes_kib = np.array([8, 32, 64, 128, 512, 2048, 8192, 32768, 65536], dtype=float)
    tick_pos = [8, 32, 128, 512, 2048, 8192, 32768, 65536]
    tick_lbl = ["8K", "32K", "128K", "512K", "2M", "8M", "32M", "64M"]

    lat_tp2 = [67.64, 67.59, 67.33, 67.61, 69.61, 102.04, 232.66, 772.32, 1474.22]
    lat_tp4 = [79.70, 78.31, 76.27, 81.03, 100.71, 147.42, 336.86, 1103.61, 2139.35]
    lat_tp8 = [87.19, 85.69, 86.22, 84.52, 136.91, 207.07, 405.17, 1280.24, 2472.94]

    bw_tp2 = [0.12, 0.48, 0.97, 1.94, 7.53, 20.55, 36.06, 43.45, 45.52]
    bw_tp4 = [0.15, 0.63, 1.29, 2.43, 7.81, 21.34, 37.35, 45.61, 47.05]
    bw_tp8 = [0.16, 0.67, 1.33, 2.71, 6.70, 17.72, 36.23, 45.87, 47.49]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), layout="constrained")

    # Left: Latency (log-log) + aiter 1-stage IPC points
    ax1.plot(sizes_kib, lat_tp2, marker="o", color=BLUE, linewidth=2, markersize=4.5, label="RCCL TP=2")
    ax1.plot(sizes_kib, lat_tp4, marker="s", color=TEAL, linewidth=2, markersize=4.2, label="RCCL TP=4")
    ax1.plot(sizes_kib, lat_tp8, marker="^", color=AMBER, linewidth=2, markersize=4.5, label="RCCL TP=8")
    ax1.scatter([128, 32768], [11.4, 868.3], marker="D", s=64, color="#dc2626", zorder=5, label="aiter 1-stage IPC (TP=2)")
    ax1.annotate(
        "IPC 11.4 µs\n(快 5.9×)",
        xy=(128, 11.4),
        xytext=(24, 15.0),
        fontsize=8.6,
        color="#b91c1c",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9),
    )
    ax1.annotate(
        "IPC 868.3 µs\n(慢于 RCCL 772.3)",
        xy=(32768, 868.3),
        xytext=(1500, 1800),
        fontsize=8.4,
        color="#b91c1c",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.9),
    )
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(tick_pos, tick_lbl)
    ax1.set_ylim(7, 4500)
    ax1.set_xlabel("BF16 消息大小 (B，对数刻度)")
    ax1.set_ylabel("AllReduce 延迟 (µs，对数刻度)")
    ax1.set_title("BW100 PCIe · 延迟与 IPC 交叉点", loc="left", fontsize=11.5, fontweight="bold")
    ax1.grid(True, which="major", color=GRID)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.8)

    # Right: Bus bandwidth (log x, linear y)
    ax2.plot(sizes_kib, bw_tp2, marker="o", color=BLUE, linewidth=2, markersize=4.5, label="TP=2 (峰值 45.5 GB/s)")
    ax2.plot(sizes_kib, bw_tp4, marker="s", color=TEAL, linewidth=2, markersize=4.2, label="TP=4 (峰值 47.1 GB/s)")
    ax2.plot(sizes_kib, bw_tp8, marker="^", color=AMBER, linewidth=2, markersize=4.5, label="TP=8 (峰值 47.5 GB/s)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(tick_pos, tick_lbl)
    ax2.set_ylim(0, 56)
    ax2.set_xlabel("BF16 消息大小 (B，对数刻度)")
    ax2.set_ylabel("总线带宽 (GB/s)")
    ax2.set_title("BW100 PCIe · RCCL 总线带宽曲线", loc="left", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", color=GRID)
    ax2.legend(loc="upper left", frameon=False, fontsize=9.0)

    finish(fig, output, "rccl-allreduce-pcie.png")


def plot_w8a8_and_moe_grouped(output):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), layout="constrained")

    # Left: W8A8 SmoothQuant speedup vs BF16
    w_labels = [
        "Prefill 4096³ (464.9 TOPS)",
        "Prefill 2048×4096 (461.5)",
        "Prefill 2048×12288 (425.0)",
        "Decode B=1 (0.020 ms)",
        "Decode B=8 (0.023 ms)",
        "Decode B=16 (0.025 ms)",
        "Decode B=64 (90.5 TOPS)",
    ]
    w_sp = [1.77, 1.77, 1.61, 1.70, 1.42, 1.27, 1.69]
    w_colors = [BLUE, BLUE, BLUE, TEAL, TEAL, TEAL, AMBER]
    bars = ax1.barh(w_labels, w_sp, height=0.58, color=w_colors)
    ax1.bar_label(bars, labels=[f"{v:.2f}×" for v in w_sp], padding=4, fontsize=9.2)
    ax1.axvline(1.0, color=SLATE, linestyle="--", linewidth=1.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 2.15)
    ax1.set_xlabel("相对 BF16 (rocBLAS) 加速比")
    ax1.set_title("lightop W8A8 INT8 提速对照", loc="left", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", color=GRID)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", labelsize=9.0)

    # Right: MoE Grouped GEMM vs Naive loop (ms)
    tokens = ["1\n(8 E)", "8\n(64 E)", "16\n(64 E)", "64\n(64 E)", "512\n(64 E)", "2048\n(64 E)"]
    naive_ms = [0.2394, 1.9001, 1.8635, 1.8927, 1.8862, 1.9023]
    masked_ms = [0.0796, 0.5064, 0.5080, 0.5123, 0.5431, 0.6402]
    sp_labels = ["3.01×", "3.75×", "3.67×", "3.69×", "3.47×", "2.97×"]
    x = np.arange(len(tokens))
    w = 0.36
    b1 = ax2.bar(x - w / 2, naive_ms, w, label="Naive 逐专家循环", color=SLATE)
    b2 = ax2.bar(x + w / 2, masked_ms, w, label="lightop Masked Grouped", color=BLUE)
    for i, sp in enumerate(sp_labels):
        ax2.text(x[i], max(naive_ms[i], masked_ms[i]) + 0.06, sp, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)
    ax2.set_xticks(x, tokens)
    ax2.set_ylim(0, 2.55)
    ax2.set_xlabel("输入 Token 数（括号为激活专家数）")
    ax2.set_ylabel("耗时 (ms，越低越好)")
    ax2.set_title("MoE (E=64, top_k=8) 算子耗时对比", loc="left", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="y", color=GRID)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper center", ncol=2, frameon=False, fontsize=9.0)

    finish(fig, output, "w8a8-and-moe-grouped.png")


def plot_attention_fa2_paged_kv(output):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.1), layout="constrained")

    # Left: Prefill FA2 vs Eager (log y-axis)
    seqs = ["S=512", "S=2048", "S=4096", "S=8192"]
    x = np.arange(len(seqs))
    w = 0.36
    fa_ms = [0.1120, 0.5021, 1.4770, 4.8163]
    eager_ms = [0.4004, 4.6166, 17.6698]

    ax1.bar(x[:3] - w / 2, eager_ms, w, label="Eager Attention", color=SLATE)
    ax1.bar(x + w / 2, fa_ms, w, label="FlashAttention-2", color=BLUE)
    ax1.bar(x[3] - w / 2, [0.001], w, alpha=0.0)
    for i, sp in enumerate(["3.58×", "9.19×", "11.96×"]):
        ax1.text(x[i] - w / 2, eager_ms[i] * 1.15, f"{eager_ms[i]:.2f}", ha="center", va="bottom", fontsize=8.0, color="#334155")
        ax1.text(x[i] + w / 2, fa_ms[i] * 1.15, f"{fa_ms[i]:.2f}", ha="center", va="bottom", fontsize=8.0, color=BLUE)
        ax1.text(x[i], eager_ms[i] * 1.68, sp, ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TEAL)
    ax1.text(x[3] + w / 2, fa_ms[3] * 1.15, "4.82\n(114.2 TF)", ha="center", va="bottom", fontsize=8.0, color=BLUE)
    ax1.text(x[3] - w / 2, 0.35, "Eager\nOOM", ha="center", va="center", fontsize=8.0, color="#b91c1c", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fee2e2", ec="none"))
    ax1.annotate("省显存 36.9×\n(5.3 GiB → 144.5 MiB)", xy=(2 + w / 2, 1.55), xytext=(2.85, 23.0),
                 ha="center", fontsize=8.3, color=AMBER, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.85, connectionstyle="arc3,rad=0.12"))

    ax1.set_yscale("log")
    ax1.set_xticks(x, seqs)
    ax1.set_ylim(0.05, 110)
    ax1.set_ylabel("耗时 (ms，对数刻度，越低越好)")
    ax1.set_title("Prefill FA2 vs Eager (GQA 32:8, D=128)", loc="left", fontsize=11.3, fontweight="bold")
    ax1.grid(axis="y", color=GRID)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.8)

    # Right: Decode PagedAttention effective KV bandwidth vs KV read volume (MiB)
    ax2.plot([4, 16, 32], [117.8, 398.5, 605.4], marker="o", color=BLUE, linewidth=2, label="B=1 (S_kv=1K/4K/8K)")
    ax2.plot([32, 128, 256], [616.8, 834.6, 879.3], marker="s", color=TEAL, linewidth=2, label="B=8 (S_kv=1K/4K/8K)")
    ax2.plot([64, 256, 512], [730.1, 886.0, 916.5], marker="^", color=AMBER, linewidth=2, label="B=16 (S_kv=1K/4K/8K)")
    ax2.axhline(1367, color=SLATE, linestyle="--", linewidth=1.2)
    ax2.text(4.3, 1390, "E01 float4 拷贝上限 1367 GB/s", fontsize=8.3, color=SLATE)
    ax2.axhline(1290, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax2.text(4.3, 1205, "HBM 只读实测上限 ~1290 GB/s", fontsize=8.3, color="#64748b")
    ax2.annotate("916.5 GB/s\n(67.0% 拷贝上限)", xy=(512, 916.5), xytext=(120, 1020),
                 fontsize=8.4, color=AMBER, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.8))

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([4, 16, 32, 64, 128, 256, 512], ["4", "16", "32", "64", "128", "256", "512"])
    ax2.set_ylim(0, 1520)
    ax2.set_xlabel("单层单步 KV 读取总量 (MiB，对数刻度)")
    ax2.set_ylabel("有效 KV 带宽 (GB/s)")
    ax2.set_title("Decode PagedAttention 带宽 (page_size=64)", loc="left", fontsize=11.3, fontweight="bold")
    ax2.grid(axis="y", color=GRID)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.8)

    finish(fig, output, "attention-fa2-paged-kv.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--font", type=Path, help="Path to a font with Chinese glyphs")
    args = parser.parse_args()

    if args.font:
        font_manager.fontManager.addfont(args.font)
        family = font_manager.FontProperties(fname=args.font).get_name()
    else:
        available = set(font_manager.get_font_names())
        family = next(
            (name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei") if name in available),
            None,
        )
        if family is None:
            parser.error("Provide a Chinese font with --font")

    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#94a3b8",
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0f172a",
        "ytick.major.size": 0,
        "axes.unicode_minus": False,
    })

    args.output.mkdir(parents=True, exist_ok=True)
    plot_e10_infer_gemm(args.output)
    plot_sglang_hipgraph_hotspot(args.output)
    plot_rccl_allreduce_pcie(args.output)
    plot_w8a8_and_moe_grouped(args.output)
    plot_attention_fa2_paged_kv(args.output)
    print(f"Generated 5 figures in {args.output}")


if __name__ == "__main__":
    main()
