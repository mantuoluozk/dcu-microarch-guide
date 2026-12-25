"""Multi-card RCCL AllReduce benchmark on BW100 (gfx936).

Measures BF16 AllReduce latency, algorithm bandwidth, and bus bandwidth across
Decode-like (8 KiB - 512 KiB) and Prefill-like (2 MiB - 64 MiB) message sizes
for TP=2, 4, 8 using torchrun + NCCL/RCCL backend.
"""

import argparse
import json
import os
import statistics
import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="/work/exp15_rccl.json")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Decode sizes match hidden_size=4096 BF16 (8 KiB per token)
    sizes = [
        ("8KiB_1x4096", 1 * 4096),
        ("32KiB_4x4096", 4 * 4096),
        ("64KiB_8x4096", 8 * 4096),
        ("128KiB_16x4096", 16 * 4096),
        ("512KiB_64x4096", 64 * 4096),
        ("2MiB_256x4096", 256 * 4096),
        ("8MiB_1024x4096", 1024 * 4096),
        ("32MiB_4096x4096", 4096 * 4096),
        ("64MiB_8192x4096", 8192 * 4096),
    ]

    # Numerical sanity check
    check_buf = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
    dist.all_reduce(check_buf, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    expected = float(world_size)
    max_err = (check_buf.float() - expected).abs().max().item()
    assert max_err < 1e-3, f"AllReduce correctness failed on rank {rank}: max_err={max_err}"

    records = []
    for tag, numel in sizes:
        buf = torch.ones(numel, device="cuda", dtype=torch.bfloat16)
        nbytes = numel * 2  # BF16

        for _ in range(args.warmup):
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        dist.barrier()

        samples_us = []
        for _ in range(args.rounds):
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            end.record()
            torch.cuda.synchronize()
            elapsed_ms = start.elapsed_time(end)
            samples_us.append(elapsed_ms * 1000.0 / args.iters)

        # Gather max latency across ranks per round to reflect true collective wall time
        local_t = torch.tensor(samples_us, device="cuda", dtype=torch.float64)
        dist.all_reduce(local_t, op=dist.ReduceOp.MAX)
        round_max_us = local_t.cpu().tolist()
        med_us = statistics.median(round_max_us)
        sec = med_us * 1e-6
        algo_bw_gbs = (nbytes / sec) / 1e9
        bus_factor = 2.0 * (world_size - 1) / world_size
        bus_bw_gbs = bus_factor * algo_bw_gbs

        rec = {
            "tag": tag,
            "numel": numel,
            "bytes": nbytes,
            "median_us": round(med_us, 2),
            "min_us": round(min(round_max_us), 2),
            "max_us": round(max(round_max_us), 2),
            "algo_bw_gb_s": round(algo_bw_gbs, 2),
            "bus_bw_gb_s": round(bus_bw_gbs, 2),
        }
        records.append(rec)
        if rank == 0:
            print(
                f"TP={world_size} | {tag:<16s} | {nbytes / 1024.0:8.1f} KiB | "
                f"{med_us:8.2f} us | algo={algo_bw_gbs:7.2f} GB/s | bus={bus_bw_gbs:7.2f} GB/s"
            )

    if rank == 0:
        payload = {
            "world_size": world_size,
            "dtype": "bfloat16",
            "device_name": torch.cuda.get_device_name(0),
            "gcn_arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None),
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
            "warmup": args.warmup,
            "rounds": args.rounds,
            "iters": args.iters,
            "sanity_max_err": max_err,
            "results": records,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved RCCL benchmark JSON to {args.out_json}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
