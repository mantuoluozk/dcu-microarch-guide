"""4.2 MoE Grouped GEMM benchmark on BW100 (gfx936).

Compares Naive per-expert PyTorch GEMM loop (E separate kernel launches) against
lightop.m_grouped_w16a16_gemm_nt_contig_asm and lightop.m_grouped_bf16_gemm_nt_masked
across Decode (small tokens) and Prefill (large tokens) regimes.
"""

import argparse
import json
import statistics
import torch
import lightop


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="/data2/zk-microarch-exp/exp42_moe_results.json")
    args = parser.parse_args()

    torch.manual_seed(42)
    E = 64
    top_k = 8
    K = 2048
    N = 1536  # Qwen3.5/3.6-35B-A3B style expert projection

    w = (torch.randn((E, N, K), device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()

    results = []
    # Sweep total tokens (each token routed to top_k=8 experts -> total routed rows = num_tokens * top_k)
    for num_tokens in (1, 8, 16, 64, 512, 2048):
        total_rows = num_tokens * top_k
        # Uniform routing simulation across E experts (or active subset when total_rows < E)
        expert_assign = torch.arange(total_rows, device="cuda", dtype=torch.int32) % E
        # Sort by expert (Permute step!)
        m_indices, _ = torch.sort(expert_assign)
        counts = torch.bincount(m_indices, minlength=E).tolist()
        active_experts = sum(1 for c in counts if c > 0)

        a_contig = (torch.randn((total_rows, K), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()

        # Precompute slice boundaries for naive loop
        slices = []
        offset = 0
        for e_id, c in enumerate(counts):
            if c > 0:
                slices.append((e_id, offset, offset + c))
                offset += c

        # 1. Naive per-expert loop (sequential launches per active expert)
        out_naive = torch.empty((total_rows, N), device="cuda", dtype=torch.bfloat16)

        def run_naive():
            for e_id, st, ed in slices:
                torch.matmul(a_contig[st:ed], w[e_id].t(), out=out_naive[st:ed])

        run_naive()
        torch.cuda.synchronize()
        ms_naive = bench_median_ms(run_naive)

        # 2. lightop contiguous grouped GEMM (single launch)
        out_contig = torch.empty((total_rows, N), device="cuda", dtype=torch.bfloat16)
        ms_contig = None
        err_contig = None
        try:
            # Pad to multiple of 128 if required; test raw first, fallback to padded
            lightop.m_grouped_w16a16_gemm_nt_contig_asm(a_contig, w, out_contig, m_indices)
            torch.cuda.synchronize()
            err_contig = (out_contig.float() - out_naive.float()).abs().max().item()
            ms_contig = bench_median_ms(lambda: lightop.m_grouped_w16a16_gemm_nt_contig_asm(a_contig, w, out_contig, m_indices))
        except Exception as exc:
            err_contig = f"ERR: {exc}"

        # 3. lightop masked grouped GEMM (padded per-expert slots, ideal for Decode / CUDA Graph fixed shapes)
        max_m = max(16, ((max(counts) + 15) // 16) * 16)
        a_masked = torch.zeros((E, max_m, K), device="cuda", dtype=torch.bfloat16)
        for e_id, st, ed in slices:
            a_masked[e_id, :ed - st] = a_contig[st:ed]
        masked_m = torch.tensor(counts, device="cuda", dtype=torch.int32)
        d_masked = torch.empty((E, max_m, N), device="cuda", dtype=torch.bfloat16)
        exp_m = max(1, total_rows // E)
        ms_masked = None
        err_masked = None
        try:
            lightop.m_grouped_bf16_gemm_nt_masked(a_masked, w, d_masked, masked_m, exp_m)
            torch.cuda.synchronize()
            errs = []
            for e_id, st, ed in slices:
                errs.append((d_masked[e_id, :ed - st].float() - out_naive[st:ed].float()).abs().max().item())
            err_masked = max(errs) if errs else 0.0
            ms_masked = bench_median_ms(lambda: lightop.m_grouped_bf16_gemm_nt_masked(a_masked, w, d_masked, masked_m, exp_m))
        except Exception as exc:
            err_masked = f"ERR: {exc}"

        flops = 2.0 * total_rows * N * K
        row = {
            "num_tokens": num_tokens,
            "total_routed_rows": total_rows,
            "active_experts": active_experts,
            "avg_rows_per_active_expert": round(total_rows / active_experts, 2),
            "flops": flops,
            "naive_loop_ms": round(ms_naive, 4),
            "naive_tflops": round(flops / (ms_naive * 1e-3) / 1e12, 2),
            "contig_asm_ms": round(ms_contig, 4) if ms_contig else None,
            "contig_asm_tflops": round(flops / (ms_contig * 1e-3) / 1e12, 2) if ms_contig else None,
            "contig_speedup_vs_naive": round(ms_naive / ms_contig, 2) if ms_contig else None,
            "contig_err": round(err_contig, 4) if isinstance(err_contig, float) else err_contig,
            "masked_ms": round(ms_masked, 4) if ms_masked else None,
            "masked_tflops": round(flops / (ms_masked * 1e-3) / 1e12, 2) if ms_masked else None,
            "masked_speedup_vs_naive": round(ms_naive / ms_masked, 2) if ms_masked else None,
            "masked_err": round(err_masked, 4) if isinstance(err_masked, float) else err_masked,
        }
        results.append(row)
        print(
            f"tokens={num_tokens:4d} (rows={total_rows:5d}, active_E={active_experts:2d}) | "
            f"Naive={row['naive_loop_ms']:7.4f} ms ({row['naive_tflops']:5.1f} TFLOPS) | "
            f"Contig={row['contig_asm_ms']} ms ({row['contig_speedup_vs_naive']}x, err={row['contig_err']}) | "
            f"Masked={row['masked_ms']} ms ({row['masked_speedup_vs_naive']}x, err={row['masked_err']})"
        )

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
