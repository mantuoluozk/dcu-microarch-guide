"""MoE EP All-to-All RCCL benchmark across EP=2, 4, 8 on Hygon DCU.

Usage:
  HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 advanced/16_rccl_alltoall_bench.py --out-json a2a_ep2.json
  HIP_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 advanced/16_rccl_alltoall_bench.py --out-json a2a_ep4.json
  HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 advanced/16_rccl_alltoall_bench.py --out-json a2a_ep8.json
"""

import argparse
import json
import os
import statistics
import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="rccl_alltoall.json")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Total per-rank send/recv payload sizes (BF16, simulating MoE token dispatch/combine)
    sizes_bytes = [
        8 * 1024,
        32 * 1024,
        64 * 1024,
        128 * 1024,
        512 * 1024,
        2 * 1024 * 1024,
        8 * 1024 * 1024,
        32 * 1024 * 1024,
        64 * 1024 * 1024,
    ]

    results = []
    for nbytes in sizes_bytes:
        nelem = nbytes // 2  # BF16
        nelem = (nelem // world_size) * world_size
        actual_bytes = nelem * 2
        inp = torch.full((nelem,), float(rank + 1), device=device, dtype=torch.bfloat16)
        out = torch.empty_like(inp)

        # Correctness check
        dist.all_to_all_single(out, inp)
        torch.cuda.synchronize()
        chunk = nelem // world_size
        max_err = 0.0
        for src in range(world_size):
            diff = (out[src * chunk:(src + 1) * chunk].float() - float(src + 1)).abs().max().item()
            if diff > max_err:
                max_err = diff

        # Warmup
        for _ in range(10):
            dist.all_to_all_single(out, inp)
        torch.cuda.synchronize()
        dist.barrier()

        samples_us = []
        for _ in range(args.rounds):
            dist.barrier()
            st = torch.cuda.Event(enable_timing=True)
            ed = torch.cuda.Event(enable_timing=True)
            st.record()
            for _ in range(args.iters):
                dist.all_to_all_single(out, inp)
            ed.record()
            torch.cuda.synchronize()
            samples_us.append(st.elapsed_time(ed) * 1000.0 / args.iters)

        med_us = statistics.median(samples_us)
        t_tensor = torch.tensor([med_us], device=device, dtype=torch.float64)
        dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
        worst_us = t_tensor.item()

        # Effective cross-rank bus bandwidth: ((N - 1) / N) * bytes / t
        bus_bw = ((world_size - 1.0) / world_size) * actual_bytes / (worst_us * 1e-6) / 1e9

        if rank == 0:
            label = f"{actual_bytes // 1024} KiB" if actual_bytes < 1024 * 1024 else f"{actual_bytes // (1024 * 1024)} MiB"
            print(f"EP={world_size} | {label:>8s} | lat={worst_us:8.2f} us | bus_bw={bus_bw:6.2f} GB/s | err={max_err}")
            results.append({
                "label": label,
                "size_bytes": actual_bytes,
                "median_us": round(worst_us, 2),
                "bus_bw_gb_s": round(bus_bw, 2),
                "max_err": round(max_err, 5),
            })

    if rank == 0:
        props = torch.cuda.get_device_properties(0)
        payload = {
            "device": props.name,
            "gcnArchName": getattr(props, "gcnArchName", "unknown"),
            "world_size": world_size,
            "results": results,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved All-to-All JSON to {args.out_json}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
