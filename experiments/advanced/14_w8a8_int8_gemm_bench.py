"""4.2 W8A8 INT8 vs BF16 GEMM benchmark on BW100 (gfx936).

Compares PyTorch BF16 (rocBLAS) against lightop.gemm_w8a8_smooth (per-token/per-channel INT8)
and lightop.gemm_w8a8_asm (128x128 blockwise INT8) across Qwen3-8B Prefill and Decode shapes,
with FP32 reference numerical checks.
"""

import argparse
import json
import statistics
import torch
import lightop


def bench_median_ms(fn, warmup=10, rounds=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        st = torch.cuda.Event(enable_timing=True)
        ed = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            fn()
        ed.record()
        torch.cuda.synchronize()
        samples.append(st.elapsed_time(ed) / iters)
    return statistics.median(samples)


def unwrap_out(ret):
    if isinstance(ret, tuple):
        return ret[1] if len(ret) >= 2 else ret[0]
    return ret


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="./exp42_w8a8_results.json")
    parser.add_argument("--skip-block-asm", action="store_true", help="Skip blockwise INT8 ASM if .co is unavailable on target arch")
    args = parser.parse_args()

    torch.manual_seed(42)
    shapes = [
        ("Prefill_4096", 4096, 4096, 4096),
        ("Prefill_2048", 2048, 4096, 4096),
        ("Prefill_2048_MLP", 2048, 12288, 4096),
        ("Decode_B1", 1, 4096, 4096),
        ("Decode_B8", 8, 4096, 4096),
        ("Decode_B16", 16, 4096, 4096),
        ("Decode_B64", 64, 4096, 4096),
        ("Decode_B16_MLP", 16, 12288, 4096),
    ]

    rows = []
    for tag, M, N, K in shapes:
        a_bf = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        b_bf = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
        ms_bf = bench_median_ms(lambda: torch.matmul(a_bf, b_bf.t()))

        # Per-token / per-channel INT8 quantization
        sa = (a_bf.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 127.0).float().contiguous()  # (M, 1)
        sb = (b_bf.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 127.0).float().contiguous()  # (N, 1)
        a_i8 = (a_bf.float() / sa).round().clamp(-127, 127).to(torch.int8).contiguous()          # (M, K)
        b_i8 = (b_bf.float() / sb).round().clamp(-127, 127).to(torch.int8).contiguous()          # (N, K)
        b_col = b_i8.t()                                                                         # (K, N), non-contiguous
        ref_ch = torch.matmul(a_i8.float() * sa, (b_i8.float() * sb).t())

        flops = 2.0 * M * N * K
        bf_bytes = (M * K + N * K + M * N) * 2.0
        i8_bytes = M * K + N * K + M * N * 2.0

        w8_res = {}
        # 1. lightop.gemm_w8a8_smooth (requires b non-contiguous (K, N))
        for sa_cand, sb_cand in [
            (sa, sb.t().contiguous()),
            (sa.squeeze(1), sb.squeeze(1)),
            (sa, sb),
        ]:
            try:
                ret = lightop.gemm_w8a8_smooth(a_i8, b_col, sa_cand, sb_cand, None, torch.bfloat16)
                out = unwrap_out(ret)
                if out is None:
                    continue
                torch.cuda.synchronize()
                err = (out.float() - ref_ch).abs().max().item()
                if err < 0.2:
                    ms = bench_median_ms(lambda sc1=sa_cand, sc2=sb_cand: lightop.gemm_w8a8_smooth(a_i8, b_col, sc1, sc2, None, torch.bfloat16))
                    w8_res["lightop_w8a8_smooth"] = {
                        "ms": round(ms, 4),
                        "tops": round(flops / (ms * 1e-3) / 1e12, 2),
                        "eff_gb_s": round(i8_bytes / (ms * 1e-3) / 1e9, 1),
                        "speedup_vs_bf16": round(ms_bf / ms, 2),
                        "err": round(err, 4),
                    }
                    break
            except Exception as e:
                w8_res["smooth_last_err"] = str(e)[:120]

        # 2. lightop.gemm_w8a8_asm (128x128 blockwise INT8; skip if requested or .co absent)
        if not args.skip_block_asm:
            try:
                sa_blk = torch.full((M, K // 128), 0.01, device="cuda", dtype=torch.float32)
                sb_blk = torch.full((N // 128, K // 128), 0.01, device="cuda", dtype=torch.float32)
                ref_blk = torch.matmul(a_i8.float(), b_i8.float().t()) * 0.0001
                out = unwrap_out(lightop.gemm_w8a8_asm(a_i8, b_i8, sa_blk, sb_blk, [128, 128], torch.bfloat16))
                torch.cuda.synchronize()
                err = (out.float() - ref_blk).abs().max().item()
                if err < 0.2:
                    ms = bench_median_ms(lambda: lightop.gemm_w8a8_asm(a_i8, b_i8, sa_blk, sb_blk, [128, 128], torch.bfloat16))
                    w8_res["lightop_w8a8_asm_blk128"] = {
                        "ms": round(ms, 4),
                        "tops": round(flops / (ms * 1e-3) / 1e12, 2),
                        "eff_gb_s": round(i8_bytes / (ms * 1e-3) / 1e9, 1),
                        "speedup_vs_bf16": round(ms_bf / ms, 2),
                        "err": round(err, 4),
                    }
            except Exception as e:
                w8_res["asm_err"] = str(e)[:120]

        bf_tf = round(flops / (ms_bf * 1e-3) / 1e12, 2)
        bf_gb = round(bf_bytes / (ms_bf * 1e-3) / 1e9, 1)
        rec = {
            "tag": tag, "M": M, "N": N, "K": K,
            "bf16_ms": round(ms_bf, 4), "bf16_tflops": bf_tf, "bf16_gb_s": bf_gb,
            "w8a8": w8_res,
        }
        rows.append(rec)
        print(f"{tag:<18s} | BF16={ms_bf:7.4f}ms ({bf_tf:6.1f}TF, {bf_gb:6.1f}GB/s) | {w8_res}")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
