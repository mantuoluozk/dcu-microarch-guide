"""4.3 Prefill FlashAttention & Decode PagedAttention Split-KV benchmark on BW100 (gfx936).

Geometry matches Qwen3-8B: num_q_heads=32, num_kv_heads=8 (GQA 4:1), head_dim=128, BF16.
"""

import argparse
import json
import math
import statistics
import torch
import flash_attn


def bench_median_ms(fn, warmup=10, rounds=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) / iters)
    return statistics.median(samples)


def eager_causal_gqa(q, k, v):
    # q: (B, S, Hq, D), k/v: (B, S, Hkv, D)
    B, S, Hq, D = q.shape
    Hkv = k.shape[2]
    rep = Hq // Hkv
    qf = q.transpose(1, 2)  # (B, Hq, S, D)
    kf = k.transpose(1, 2).repeat_interleave(rep, dim=1)
    vf = v.transpose(1, 2).repeat_interleave(rep, dim=1)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    mask = torch.triu(torch.ones((S, S), device=q.device, dtype=torch.bool), diagonal=1)
    scores.masked_fill_(mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(probs, vf).transpose(1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="/data2/zk-microarch-exp/exp43_attention_results.json")
    args = parser.parse_args()

    torch.manual_seed(42)
    Hq, Hkv, D = 32, 8, 128
    dtype = torch.bfloat16

    prefill_results = []
    print("=== Part A: Prefill FlashAttention-2 vs Eager Attention (B=1, Hq=32, Hkv=8, D=128, BF16, causal) ===")
    for S in (512, 2048, 4096, 8192):
        q = torch.randn((1, S, Hq, D), device="cuda", dtype=dtype) * 0.1
        k = torch.randn((1, S, Hkv, D), device="cuda", dtype=dtype) * 0.1
        v = torch.randn((1, S, Hkv, D), device="cuda", dtype=dtype) * 0.1

        # Causal attention FLOPs = 2 * B * Hq * S^2 * D (half of 4*B*Hq*S^2*D)
        flops = 2.0 * 1 * Hq * S * S * D

        torch.cuda.reset_peak_memory_stats()
        out_fa = flash_attn.flash_attn_func(q, k, v, causal=True)
        torch.cuda.synchronize()
        fa_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        ms_fa = bench_median_ms(lambda: flash_attn.flash_attn_func(q, k, v, causal=True))

        ms_eager = None
        eager_mem_mb = None
        max_err = None
        if S <= 4096:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            out_e = eager_causal_gqa(q, k, v)
            torch.cuda.synchronize()
            eager_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            max_err = (out_fa.float() - out_e.float()).abs().max().item()
            ms_eager = bench_median_ms(lambda: eager_causal_gqa(q, k, v), warmup=5, rounds=3, iters=10)

        rec = {
            "seq_len": S,
            "flops": flops,
            "fa2_ms": round(ms_fa, 4),
            "fa2_tflops": round(flops / (ms_fa * 1e-3) / 1e12, 2),
            "fa2_peak_mem_mib": round(fa_mem_mb, 1),
            "eager_ms": round(ms_eager, 4) if ms_eager else None,
            "eager_peak_mem_mib": round(eager_mem_mb, 1) if eager_mem_mb else None,
            "speedup": round(ms_eager / ms_fa, 2) if ms_eager else None,
            "max_err": round(max_err, 5) if max_err is not None else None,
        }
        prefill_results.append(rec)
        print(
            f"  S={S:5d} | FA2={rec['fa2_ms']:7.4f} ms ({rec['fa2_tflops']:6.2f} TFLOPS, {rec['fa2_peak_mem_mib']:6.1f} MiB) | "
            f"Eager={rec['eager_ms']} ms ({rec['eager_peak_mem_mib']} MiB) | Speedup={rec['speedup']}x | err={rec['max_err']}"
        )

    decode_results = []
    page_size = 64  # gfx936 PagedAttention requires page_size divisible by 64 (Wave64)
    print("\n=== Part B: Decode PagedAttention Split-KV (Hq=32, Hkv=8, D=128, BF16, page_size=64) ===")
    for B in (1, 8, 16):
        for S_kv in (1024, 4096, 8192):
            num_pages_per_seq = (S_kv + page_size - 1) // page_size
            total_pages = B * num_pages_per_seq
            q = torch.randn((B, 1, Hq, D), device="cuda", dtype=dtype) * 0.1
            k_cache = torch.randn((total_pages, page_size, Hkv, D), device="cuda", dtype=dtype) * 0.1
            v_cache = torch.randn((total_pages, page_size, Hkv, D), device="cuda", dtype=dtype) * 0.1
            # Non-contiguous shuffled page table to mimic real PagedAttention fragmentation
            perm = torch.randperm(total_pages, device="cuda", dtype=torch.int32)
            block_table = perm.view(B, num_pages_per_seq).contiguous()
            seqlens = torch.full((B,), S_kv, device="cuda", dtype=torch.int32)

            kv_bytes = 2.0 * B * Hkv * S_kv * D * 2.0  # K + V BF16
            # Reference with num_splits=1
            ref_out = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache, cache_seqlens=seqlens, block_table=block_table, causal=True, num_splits=1
            )
            torch.cuda.synchronize()

            row = {"batch": B, "seq_kv": S_kv, "kv_mib": round(kv_bytes / (1024 * 1024), 2), "splits": {}}
            for ns in (1, 0, 8, 16):
                out = flash_attn.flash_attn_with_kvcache(
                    q, k_cache, v_cache, cache_seqlens=seqlens, block_table=block_table, causal=True, num_splits=ns
                )
                torch.cuda.synchronize()
                err = (out.float() - ref_out.float()).abs().max().item()
                ms = bench_median_ms(
                    lambda ns=ns: flash_attn.flash_attn_with_kvcache(
                        q, k_cache, v_cache, cache_seqlens=seqlens, block_table=block_table, causal=True, num_splits=ns
                    )
                )
                bw = kv_bytes / (ms * 1e-3) / 1e9
                row["splits"][str(ns)] = {"ms": round(ms, 4), "eff_kv_gb_s": round(bw, 1), "max_err": round(err, 5)}

            decode_results.append(row)
            s1 = row["splits"]["1"]
            s0 = row["splits"]["0"]
            s8 = row["splits"]["8"]
            s16 = row["splits"]["16"]
            print(
                f"  B={B:2d}, S_kv={S_kv:4d} ({row['kv_mib']:6.1f} MiB) | "
                f"split=1: {s1['ms']:6.4f} ms ({s1['eff_kv_gb_s']:6.1f} GB/s) | "
                f"auto(0): {s0['ms']:6.4f} ms ({s0['eff_kv_gb_s']:6.1f} GB/s) | "
                f"split=8: {s8['ms']:6.4f} ms ({s8['eff_kv_gb_s']:6.1f} GB/s) | "
                f"split=16: {s16['ms']:6.4f} ms ({s16['eff_kv_gb_s']:6.1f} GB/s)"
            )

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"prefill": prefill_results, "decode_paged": decode_results}, f, indent=2)
    print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
