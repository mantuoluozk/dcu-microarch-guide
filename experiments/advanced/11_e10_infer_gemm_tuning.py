"""E10: Real LLM inference-shape GEMM ablation & tuning on BW100 (gfx936).

Compares PyTorch (rocBLAS FP16), Triton Prefill Tile (128x128x32), Triton Decode Narrow Tile
(with and without Split-K), and W8A8 INT8 GEMM (sgl_kernel.int8_scaled_mm / aiter) across
Qwen3-8B (H=4096, I=12288) Prefill and Decode shapes.
"""

import argparse
import json
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def gemm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_rem) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.float16), mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def gemm_splitk_kernel(
    a_ptr, b_ptr, partial_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_ps, stride_pm, stride_pn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n

    k_per_split = tl.cdiv(K, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_pos = k_start
    while k_pos < k_end:
        cur_k = k_pos + offs_k
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + cur_k[None, :] * stride_ak
        b_ptrs = b_ptr + cur_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (cur_k[None, :] < k_end), other=0.0)
        b = tl.load(b_ptrs, mask=(cur_k[:, None] < k_end) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        k_pos += BLOCK_K

    out_ptrs = partial_ptr + pid_k * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn
    tl.store(out_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@triton.jit
def splitk_reduce_kernel(
    partial_ptr, out_ptr,
    M, N,
    stride_ps, stride_pm, stride_pn,
    stride_om, stride_on,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for s in range(SPLIT_K):
        p = tl.load(partial_ptr + s * stride_ps + pid_m * stride_pm + offs_n * stride_pn, mask=mask, other=0.0)
        acc += p
    tl.store(out_ptr + pid_m * stride_om + offs_n * stride_on, acc.to(tl.float16), mask=mask)


def bench_median_ms(fn, warmup=10, rounds=5, iters=30):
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
    return statistics.median(samples), samples


def run_triton_standard(a, b, c, bm, bn, bk, group_m, num_warps, num_stages=1, save_isa=None):
    M, K = a.shape
    _, N = b.shape
    grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
    compiled = gemm_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group_m,
        num_warps=num_warps, num_stages=num_stages,
    )
    if save_isa:
        with open(save_isa, "w", encoding="utf-8") as f:
            f.write(compiled.asm["amdgcn"])
    return lambda: gemm_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=group_m,
        num_warps=num_warps, num_stages=num_stages,
    ), grid[0]


def run_triton_splitk(a, b, c, bm, bn, bk, split_k, num_warps, num_stages=1, save_isa=None):
    M, K = a.shape
    _, N = b.shape
    partial = torch.empty((split_k, M, N), device=a.device, dtype=torch.float32)
    grid1 = (triton.cdiv(M, bm) * triton.cdiv(N, bn), split_k)
    grid2 = (M, triton.cdiv(N, 256))
    compiled = gemm_splitk_kernel[grid1](
        a, b, partial, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1),
        partial.stride(0), partial.stride(1), partial.stride(2),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k,
        num_warps=num_warps, num_stages=num_stages,
    )
    splitk_reduce_kernel[grid2](
        partial, c, M, N,
        partial.stride(0), partial.stride(1), partial.stride(2),
        c.stride(0), c.stride(1),
        SPLIT_K=split_k, BLOCK_N=256, num_warps=4,
    )
    if save_isa:
        with open(save_isa, "w", encoding="utf-8") as f:
            f.write(compiled.asm["amdgcn"])

    def fn():
        gemm_splitk_kernel[grid1](
            a, b, partial, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            partial.stride(0), partial.stride(1), partial.stride(2),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k,
            num_warps=num_warps, num_stages=num_stages,
        )
        splitk_reduce_kernel[grid2](
            partial, c, M, N,
            partial.stride(0), partial.stride(1), partial.stride(2),
            c.stride(0), c.stride(1),
            SPLIT_K=split_k, BLOCK_N=256, num_warps=4,
        )
    return fn, grid1[0] * grid1[1]


def try_w8a8_bench(M, N, K, a_fp16, b_fp16):
    """Benchmark sgl_kernel.int8_scaled_mm (W8A8 per-token / per-channel INT8) with FP32 accuracy check."""
    try:
        import sgl_kernel
    except ImportError:
        return None

    # Quantize A (M, K) per-token and B^T (N, K) per-channel -> B_col_major (K, N)
    scale_a = (a_fp16.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 127.0).to(torch.float32)
    a_i8 = (a_fp16.float() / scale_a).round().clamp(-127, 127).to(torch.int8).contiguous()

    b_nk = b_fp16.t().contiguous()  # (N, K)
    scale_b = (b_nk.abs().amax(dim=1, keepdim=True).clamp(min=1e-5) / 127.0).to(torch.float32)  # (N, 1)
    b_nk_i8 = (b_nk.float() / scale_b).round().clamp(-127, 127).to(torch.int8).contiguous()
    b_kn_col = b_nk_i8.t()  # (K, N) column-major stride (1, K)
    scale_b_row = scale_b.t().contiguous()  # (1, N)

    ref_q = torch.matmul(a_i8.float() * scale_a, (b_nk_i8.float() * scale_b).t())

    for sb in (scale_b_row, scale_b.squeeze(1).contiguous(), scale_b):
        try:
            out = sgl_kernel.int8_scaled_mm(a_i8, b_kn_col, scale_a, sb, torch.float16)
            torch.cuda.synchronize()
            max_err = (out.float() - ref_q).abs().max().item()
            if max_err < 1.0:
                ms, _ = bench_median_ms(lambda: sgl_kernel.int8_scaled_mm(a_i8, b_kn_col, scale_a, sb, torch.float16))
                return {"backend": "sgl_kernel.int8_scaled_mm", "ms": ms, "max_err_vs_i8ref": round(max_err, 4)}
        except Exception:
            continue
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="/data2/zk-microarch-exp/e10_results.json")
    parser.add_argument("--isa-dir", default="/data2/zk-microarch-exp/e10_isa")
    parser.add_argument("--profile-case", help="Run only one case 6 times for hipprof PMC (e.g. decode16_prefilltile, decode16_splitk8, prefill2048_128x128x64)")
    args = parser.parse_args()

    torch.manual_seed(42)
    import os
    os.makedirs(args.isa_dir, exist_ok=True)

    if args.profile_case:
        if args.profile_case.startswith("decode16_"):
            M, N, K = 16, 4096, 4096
        else:
            M, N, K = 2048, 4096, 4096
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.05
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.05
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        if args.profile_case == "decode16_prefilltile":
            fn, _ = run_triton_standard(a, b, c, 128, 128, 32, 8, 4, 1)
        elif args.profile_case == "decode16_narrow_sk1":
            fn, _ = run_triton_standard(a, b, c, 16, 64, 64, 1, 4, 1)
        elif args.profile_case == "decode16_splitk8":
            fn, _ = run_triton_splitk(a, b, c, 16, 64, 64, 8, 4, 1)
        elif args.profile_case == "prefill2048_128x128x32":
            fn, _ = run_triton_standard(a, b, c, 128, 128, 32, 8, 4, 1)
        elif args.profile_case == "prefill2048_128x128x64":
            fn, _ = run_triton_standard(a, b, c, 128, 128, 64, 8, 4, 2)
        else:
            raise ValueError(args.profile_case)
        for _ in range(6):
            fn()
        torch.cuda.synchronize()
        return

    shapes = [
        ("Prefill_Anchor_4096", 4096, 4096, 4096),
        ("Prefill_QKV_Out_2048", 2048, 4096, 4096),
        ("Prefill_MLP_Up_2048", 2048, 12288, 4096),
        ("Decode_B1", 1, 4096, 4096),
        ("Decode_B8", 8, 4096, 4096),
        ("Decode_B16", 16, 4096, 4096),
        ("Decode_B64", 64, 4096, 4096),
        ("Decode_B16_MLP_Up", 16, 12288, 4096),
    ]

    results = []
    for tag, M, N, K in shapes:
        a = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.05
        b = torch.randn((K, N), device="cuda", dtype=torch.float16) * 0.05
        c = torch.empty((M, N), device="cuda", dtype=torch.float16)
        ref = torch.matmul(a.float(), b.float())

        flops = 2.0 * M * N * K
        fp16_bytes = (M * K + K * N + M * N) * 2.0
        ai = flops / fp16_bytes

        entry = {"tag": tag, "M": M, "N": N, "K": K, "flops": flops, "fp16_bytes": fp16_bytes, "ai_flops_per_byte": round(ai, 2), "variants": []}

        # 1. rocBLAS FP16
        out_rb = torch.matmul(a, b)
        err_rb = (out_rb.float() - ref).abs().max().item()
        ms_rb, _ = bench_median_ms(lambda: torch.matmul(a, b))
        entry["variants"].append({
            "name": "PyTorch_rocBLAS_FP16",
            "ms": round(ms_rb, 4),
            "tflops": round(flops / (ms_rb * 1e-3) / 1e12, 2),
            "eff_gb_s": round(fp16_bytes / (ms_rb * 1e-3) / 1e9, 1),
            "max_err": round(err_rb, 4),
            "grid_blocks": None,
        })

        # 2. Triton Prefill Tile 128x128x32 (baseline from E09)
        isa_p = os.path.join(args.isa_dir, f"{tag}_triton_128x128x32.s") if tag in ("Prefill_QKV_Out_2048", "Decode_B16") else None
        fn, g = run_triton_standard(a, b, c, 128, 128, 32, 8, 4, 1, save_isa=isa_p)
        err = (c.float() - ref).abs().max().item()
        ms, _ = bench_median_ms(fn)
        entry["variants"].append({
            "name": "Triton_128x128x32_4w_s1",
            "ms": round(ms, 4),
            "tflops": round(flops / (ms * 1e-3) / 1e12, 2),
            "eff_gb_s": round(fp16_bytes / (ms * 1e-3) / 1e9, 1),
            "max_err": round(err, 4),
            "grid_blocks": g,
        })

        # 3. For Prefill shapes: test tuned 128x128x64 (stages=2) & 128x256x64 (8w, stages=2)
        if M >= 512:
            for vname, bm, bn, bk, gm, nw, ns in [
                ("Triton_128x128x64_4w_s2", 128, 128, 64, 8, 4, 2),
                ("Triton_128x256x64_8w_s2", 128, 256, 64, 8, 8, 2),
            ]:
                isa_f = os.path.join(args.isa_dir, f"{tag}_{vname}.s") if tag == "Prefill_QKV_Out_2048" else None
                fn, g = run_triton_standard(a, b, c, bm, bn, bk, gm, nw, ns, save_isa=isa_f)
                err = (c.float() - ref).abs().max().item()
                ms, _ = bench_median_ms(fn)
                entry["variants"].append({
                    "name": vname,
                    "ms": round(ms, 4),
                    "tflops": round(flops / (ms * 1e-3) / 1e12, 2),
                    "eff_gb_s": round(fp16_bytes / (ms * 1e-3) / 1e9, 1),
                    "max_err": round(err, 4),
                    "grid_blocks": g,
                })
        else:
            # For Decode shapes: test Narrow BM=16, BN=64, BK=64 with SPLIT_K=1, 4, 8
            isa_sk1 = os.path.join(args.isa_dir, f"{tag}_triton_16x64x64_sk1.s") if tag == "Decode_B16" else None
            fn, g = run_triton_standard(a, b, c, 16, 64, 64, 1, 4, 1, save_isa=isa_sk1)
            err = (c.float() - ref).abs().max().item()
            ms, _ = bench_median_ms(fn)
            entry["variants"].append({
                "name": "Triton_16x64x64_4w_SK1",
                "ms": round(ms, 4),
                "tflops": round(flops / (ms * 1e-3) / 1e12, 2),
                "eff_gb_s": round(fp16_bytes / (ms * 1e-3) / 1e9, 1),
                "max_err": round(err, 4),
                "grid_blocks": g,
            })

            for sk in (4, 8):
                isa_sk = os.path.join(args.isa_dir, f"{tag}_triton_16x64x64_sk{sk}.s") if (tag == "Decode_B16" and sk == 8) else None
                fn, g = run_triton_splitk(a, b, c, 16, 64, 64, sk, 4, 1, save_isa=isa_sk)
                err = (c.float() - ref).abs().max().item()
                ms, _ = bench_median_ms(fn)
                entry["variants"].append({
                    "name": f"Triton_16x64x64_4w_SK{sk}",
                    "ms": round(ms, 4),
                    "tflops": round(flops / (ms * 1e-3) / 1e12, 2),
                    "eff_gb_s": round(fp16_bytes / (ms * 1e-3) / 1e9, 1),
                    "max_err": round(err, 4),
                    "grid_blocks": g,
                })

        # 4. W8A8 INT8 GEMM (sgl_kernel.int8_scaled_mm)
        w8 = try_w8a8_bench(M, N, K, a, b)
        if w8:
            i8_bytes = M * K * 1.0 + K * N * 1.0 + M * N * 2.0
            entry["variants"].append({
                "name": w8["backend"],
                "ms": round(w8["ms"], 4),
                "tflops": round(flops / (w8["ms"] * 1e-3) / 1e12, 2),
                "eff_gb_s": round(i8_bytes / (w8["ms"] * 1e-3) / 1e9, 1),
                "max_err": w8["max_err_vs_i8ref"],
                "grid_blocks": None,
            })

        results.append(entry)
        print(f"\n=== {tag} ({M}x{N}x{K}, AI={ai:.1f} FLOPs/B) ===")
        for v in entry["variants"]:
            print(f"  {v['name']:<28s} | {v['ms']:7.4f} ms | {v['tflops']:7.2f} TFLOPS | {v['eff_gb_s']:7.1f} GB/s | grid={v['grid_blocks']} | err={v['max_err']}")

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
