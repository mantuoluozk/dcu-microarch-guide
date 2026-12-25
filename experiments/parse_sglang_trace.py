"""Aggregate PyTorch / SGLang / vLLM Chrome trace (.trace.json / .trace.json.gz) by DCU kernel category.

Pure Python standard library (zero external dependencies).
Classifies GPU kernels into GEMM, Attention, MoE, Norm/RoPE/Elementwise, KV/Memory, Comm, and Other,
and prints Top-K kernels plus GPU busy ratio vs wall span.
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path


CATEGORY_RULES = [
    ("GEMM", ("cijk_", "gemm", "rocblas", "hipblas", "matmul", "splitk", "deepgemm", "scaled_mm", "opus")),
    ("MoE", ("moe", "grouped_gemm", "groupgemm", "fmoe", "topk")),
    ("Attention", ("flash", "fmha", "attention", "paged_attention", "attn", "softmax", "gated_delta_rule", "causal_conv1d", "chunk_fwd_kernel", "recompute_w_u")),
    ("Norm/RoPE/Act", ("rms", "norm", "rotary", "rope", "silu", "swiglu", "gelu", "act_and_mul", "elementwise", "vectorized_elementwise")),
    ("Comm", ("nccl", "rccl", "allreduce", "allgather", "alltoall", "reduce_scatter", "cross_device_reduce")),
    ("KV/Memory", ("memcpy", "memset", "copy", "cat", "scatter", "gather", "index", "kv_cache", "reshape_and_cache", "store_kv")),
]


def classify_kernel(name):
    low = name.lower()
    for cat, keywords in CATEGORY_RULES:
        if any(kw in low for kw in keywords):
            return cat
    return "Other"


def load_trace(path):
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
            return json.load(f)
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        return json.load(f)


def analyze_trace(path, top_k=10):
    data = load_trace(path)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data

    gpu_kernels = []
    for ev in events:
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime_kernel"):
            dur = float(ev.get("dur", 0.0))
            ts = float(ev.get("ts", 0.0))
            if dur > 0:
                gpu_kernels.append((ts, ts + dur, dur, ev.get("name", "unknown"), cat))

    if not gpu_kernels:
        return {"file": str(path), "error": "no GPU kernel events found"}

    gpu_kernels.sort(key=lambda x: x[0])
    # Compute union wall-time covered by GPU kernels (merged intervals)
    min_ts = gpu_kernels[0][0]
    max_ts = max(x[1] for x in gpu_kernels)
    span_us = max_ts - min_ts

    merged = []
    for s, e, _, _, _ in gpu_kernels:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(merged[-1][1], e)
    gpu_busy_us = sum(e - s for s, e in merged)

    by_cat = defaultdict(lambda: [0.0, 0])
    by_name = defaultdict(lambda: [0.0, 0, ""])
    total_kernel_us = 0.0

    for _, _, dur, name, ev_cat in gpu_kernels:
        total_kernel_us += dur
        c = "KV/Memory" if ev_cat in ("gpu_memcpy", "gpu_memset") else classify_kernel(name)
        by_cat[c][0] += dur
        by_cat[c][1] += 1
        by_name[name][0] += dur
        by_name[name][1] += 1
        by_name[name][2] = c

    cat_summary = [
        {
            "category": k,
            "total_ms": round(v[0] / 1e3, 3),
            "share_pct": round(100.0 * v[0] / total_kernel_us, 2),
            "calls": v[1],
            "avg_us": round(v[0] / v[1], 2),
        }
        for k, v in sorted(by_cat.items(), key=lambda x: x[1][0], reverse=True)
    ]

    top_kernels = [
        {
            "name": k,
            "category": v[2],
            "total_ms": round(v[0] / 1e3, 3),
            "share_pct": round(100.0 * v[0] / total_kernel_us, 2),
            "calls": v[1],
            "avg_us": round(v[0] / v[1], 2),
        }
        for k, v in sorted(by_name.items(), key=lambda x: x[1][0], reverse=True)[:top_k]
    ]

    return {
        "file": str(path),
        "total_kernel_calls": len(gpu_kernels),
        "total_kernel_ms": round(total_kernel_us / 1e3, 3),
        "wall_span_ms": round(span_us / 1e3, 3),
        "gpu_busy_ms": round(gpu_busy_us / 1e3, 3),
        "gpu_busy_ratio_pct": round(100.0 * gpu_busy_us / span_us, 1) if span_us > 0 else 0.0,
        "categories": cat_summary,
        "top_kernels": top_kernels,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", help="One or more .trace.json or .trace.json.gz files")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    out = [analyze_trace(t, args.top_k) for t in args.traces]
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    for item in out:
        print(f"\n=== Trace: {Path(item['file']).name} ===")
        if "error" in item:
            print("  ERROR:", item["error"])
            continue
        print(
            f"  GPU calls={item['total_kernel_calls']} | Sum GPU={item['total_kernel_ms']:.3f} ms | "
            f"Wall span={item['wall_span_ms']:.3f} ms | GPU busy={item['gpu_busy_ms']:.3f} ms ({item['gpu_busy_ratio_pct']:.1f}%)"
        )
        print("  --- By Category ---")
        for c in item["categories"]:
            print(f"    {c['category']:<16s} | {c['total_ms']:8.3f} ms | {c['share_pct']:6.2f}% | calls={c['calls']:5d} | avg={c['avg_us']:7.2f} us")
        print(f"  --- Top {args.top_k} Kernels ---")
        for i, k in enumerate(item["top_kernels"], 1):
            short = k["name"] if len(k["name"]) <= 72 else k["name"][:69] + "..."
            print(f"    {i:2d}. [{k['category']:<13s}] {k['total_ms']:7.3f} ms ({k['share_pct']:5.1f}%, {k['calls']:4d}x, avg {k['avg_us']:6.1f}us) {short}")


if __name__ == "__main__":
    main()
