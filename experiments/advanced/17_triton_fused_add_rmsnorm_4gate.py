"""E08 & 4-Gate End-to-End Case: Fused Residual Add + RMSNorm (Operator A).

Compares:
  v0: PyTorch Unfused (x + residual -> RMSNorm)
  v1: Triton Fused Add + RMSNorm (num_warps=4, naive baseline)
  v2: Triton Fused Add + RMSNorm (num_warps=8, tuned)
Exports .s ISA for v1 and v2 and supports --profile-variant for independent hipprof PMC capture.
"""

import argparse
import json
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    X_ptr, R_ptr, W_ptr, Y_ptr, H_ptr,
    stride_row, N: tl.constexpr, eps: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    off = row * stride_row + cols

    x = tl.load(X_ptr + off, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(R_ptr + off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    h = x + r
    tl.store(H_ptr + off, h.to(H_ptr.dtype.element_ty), mask=mask)

    var = tl.sum(h * h, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = h * rstd * w
    tl.store(Y_ptr + off, y.to(Y_ptr.dtype.element_ty), mask=mask)


def bench_median_ms(fn, warmup=10, rounds=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(rounds):
        st = torch.cuda.Event(enable_timing=True)
        ed = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            fn()
        ed.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(ed) / iters)
    return statistics.median(ts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--isa-prefix", default="")
    parser.add_argument("--profile-variant", choices=["", "v1_4w", "v2_8w"], default="")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    M, N, eps = args.rows, args.cols, 1e-6
    BLOCK_N = triton.next_power_of_2(N)
    torch.manual_seed(42)
    x = torch.randn((M, N), device="cuda", dtype=torch.float16)
    r = torch.randn((M, N), device="cuda", dtype=torch.float16)
    w = torch.randn((N,), device="cuda", dtype=torch.float16)
    y = torch.empty_like(x)
    h = torch.empty_like(x)

    if args.profile_variant:
        nw = 4 if args.profile_variant == "v1_4w" else 8
        for _ in range(6):
            fused_add_rmsnorm_kernel[(M,)](x, r, w, y, h, N, N=N, eps=eps, BLOCK_N=BLOCK_N, num_warps=nw)
        torch.cuda.synchronize()
        return

    # Gate 1: FP32 reference
    h_ref = x.float() + r.float()
    y_ref = h_ref * torch.rsqrt((h_ref * h_ref).mean(dim=-1, keepdim=True) + eps) * w.float()

    # Logical minimum bytes: read x, r (2*M*N*2B) + write h, y (2*M*N*2B) = 4 * M * N * 2B
    logical_bytes = 4.0 * M * N * 2.0

    def pytorch_unfused():
        hh = x + r
        var = (hh.float() * hh.float()).mean(dim=-1, keepdim=True)
        return (hh.float() * torch.rsqrt(var + eps)).to(torch.float16) * w, hh

    ms_pt = bench_median_ms(pytorch_unfused)
    bw_pt = logical_bytes / (ms_pt * 1e-3) / 1e9

    results = {
        "shape": [M, N],
        "logical_bytes": int(logical_bytes),
        "pytorch_unfused": {"ms": round(ms_pt, 4), "gb_s": round(bw_pt, 2), "speedup": 1.0},
    }
    print(f"Fused Add + RMSNorm ({M}x{N}, FP16, logical {logical_bytes/1e6:.1f} MB):")
    print(f"  v0 PyTorch Unfused       : {ms_pt:.4f} ms | {bw_pt:7.2f} GB/s | 1.00x")

    for name, nw in [("v1_4w", 4), ("v2_8w", 8)]:
        compiled = fused_add_rmsnorm_kernel[(M,)](x, r, w, y, h, N, N=N, eps=eps, BLOCK_N=BLOCK_N, num_warps=nw)
        torch.cuda.synchronize()
        err_y = (y.float() - y_ref).abs().max().item()
        err_h = (h.float() - h_ref).abs().max().item()
        if args.isa_prefix:
            with open(f"{args.isa_prefix}_{name}.s", "w", encoding="utf-8") as f:
                f.write(compiled.asm["amdgcn"])
        ms = bench_median_ms(lambda nw=nw: fused_add_rmsnorm_kernel[(M,)](x, r, w, y, h, N, N=N, eps=eps, BLOCK_N=BLOCK_N, num_warps=nw))
        bw = logical_bytes / (ms * 1e-3) / 1e9
        sp = ms_pt / ms
        results[name] = {"ms": round(ms, 4), "gb_s": round(bw, 2), "speedup": round(sp, 2), "err_y": round(err_y, 5), "err_h": round(err_h, 5)}
        print(f"  {name:<24s}: {ms:.4f} ms | {bw:7.2f} GB/s | {sp:5.2f}x | err_y={err_y:.5f}, err_h={err_h:.5f}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
