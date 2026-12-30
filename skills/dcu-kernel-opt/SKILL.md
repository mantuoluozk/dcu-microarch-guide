---
name: dcu-kernel-opt
description: Hygon DCU (gfx936 BW100 / gfx938 BW1100) LLM inference and HIP/Triton kernel optimization skill. Enforces the L0->L3 four-layer bubble elimination funnel, verified G1-G9 hardware guardrails, machine-readable arch profiles, and mandatory four-gate verification using repository CLI tools.
---

# Hygon DCU Kernel & LLM Inference Optimization Skill

Use this skill whenever analyzing, writing, porting, or tuning HIP C++, Triton, SGLang, or vLLM workloads on Hygon DCU (`gfx936` BW100, `gfx938` BW1100).

## 1. Repository Assets & Zero-Dependency CLI Tools

Always ground decisions in verified measurements and repository tools rather than generic GPU assumptions:

- **Hardware Profile (YAML)**: `docs/public/data/dcu-arch-profile.yaml` (verified full profiles for both `gfx936` BW100 and `gfx938` BW1101, including DTK 26.04.1 vs DTK 26.10 deltas).
- **Methodology & Guardrails**: `docs/00-plan/methodology.md` and `docs/05-modeling/auto-analysis.md`.
- **Framework Trace Aggregator**:
  ```bash
  python3 experiments/parse_sglang_trace.py <trace.json.gz> [--json]
  ```
- **Roofline + ISA (`.s`) + PMC Diagnostic CLI**:
  ```bash
  python3 experiments/diagnose_kernel.py --arch gfx936 \
    --flops <F> --bytes <B> --time-ms <T> \
    --block-size <W> --grid-blocks <G> \
    --isa <kernel.s> --pmc <hipprof.csv> --kernel <substr> --expect-mmac --json
  ```
- **PMC Diff Tool (Before vs After)**:
  ```bash
  python3 experiments/diff_hipprof_pmc.py <before.csv> <after.csv> --kernel <substr>
  ```
- **Single-Capture PMC Summarizer**:
  ```bash
  python3 experiments/parse_hipprof_pmc.py <hipprof.csv> --kernel <substr> --expect-dispatches <N>
  ```

## 2. L0 -> L3 Four-Layer Bubble Elimination Funnel

**Never jump straight into L3 assembly or tile tuning before checking L0 and L1.** Work strictly top-down:

1. **L0 — Service Scheduling (ms–s)**: Verify no severe request queueing, Prefill blocking Decode (use Continuous Batching / Chunked Prefill), or cold Prefix Cache misses.
2. **L1 — System Dispatch & Comm (10 µs–ms)**: Run `parse_sglang_trace.py`. Check **GPU Busy Ratio** (`gpu_busy_ms / wall_span_ms`) and per-step kernel launch count. If GPU Busy < 80% (e.g., Decode without HIP Graph), fix Host dispatch bubbles first: enable **HIP Graph**, fuse short kernels (`~3 µs` fixed overhead each), replace per-expert MoE loops with single-launch Grouped GEMM, and overlap TP/EP collectives.
3. **L2 — Operator & Data Supply (hundreds of cycles)**: Classify each hotspot via Roofline (empirical ridge points — BW100 `gfx936`: VALU FP32 `14.8`, MMAC FP16 `244 FLOPs/B`; BW1101 `gfx938`: VALU FP32 `11.7`, MMAC FP16 `182.3`, MMAC FP8 `357.5 FLOPs/B`):
   - **Memory-bound (left of ridge)**: minimize HBM round-trips (fusion), enforce coalesced 128-bit loads (`float4` / `global_load_dwordx4`), use narrow `BM` / `BN` tiles for Decode GEMM to avoid CU underfill, apply W8A8/W4A16 weight compression (control VALU dequant instructions), and use Split-KV for long-context Decode Attention.
   - **Compute-bound (right of ridge)**: verify `v_mmac_*` generation, double-buffer tiles in LDS (`<= 32 KiB` cliff), eliminate 32-bank conflicts (XOR Swizzle preferred over Padding near 32 KiB), tune register blocking, and use `GROUP_M` to protect the `8 MiB` L2 cache.
4. **L3 — Microarchitecture & Instruction (1–tens of cycles)**: Inspect `.s` and `hipprof --pmc --pmc-type 3`. Enforce G1–G9 guardrails, balance TLP vs ILP, keep scalar offsets in SALU/SGPR (`VALU` FP/INT execute 99.1% serially on `gfx936`), and verify `ds_read_b128` for LDS loads.

## 3. Hard Guardrails (G1–G9)

Never violate these verified BW100 (`gfx936`) constraints:

- **G1 — Zero VGPR Spill**: Keep VGPRs `<= 256` per thread, `.vgpr_spill_count == 0`, and PMC `scr == 0`. Heavy spill on BW100 drops throughput by `22.9x`.
- **G2 — No Blind `__launch_bounds__`**: Never force lower VGPR caps to chase higher occupancy without checking spill. BW100 tests showed `18x–36x` slowdowns from forced spilling.
- **G3 — Wave64 Block Alignment**: `blockDim.x` must be a multiple of `64` (start at `256` or `512`). `block=65` is `2.21x` slower than `block=64`.
- **G4 — 32 KiB LDS Cliff**: Each CU has `64 KiB` LDS. Exceeding `32 KiB` (even by `512 B`) drops residency from `2` blocks/CU to `1` block/CU (`1.75x` slowdown on double-buffered GEMM). Prefer zero-overhead XOR Swizzle over Padding.
- **G5 — Accurate Residency Model**: Model both `gfx936` and `gfx938` using measured **`32 wave/CU`** cap (not nominal `40`) and `192 KiB/SIMD` VGPR file on `gfx936` (not `256 KiB/SIMD`). SGPR hard limit is `100` (overflows to VGPR, not Scratch).
- **G6 — Architecture-Scoped Builtins, Layouts & Tiles**: Never mix `gfx936` and `gfx938` MMAC builtins, output layouts, or static Triton tile configs (`gfx936` lacks native FP8 MMAC and `*_lit_lts`; `gfx938` LIT vs non-LIT output columns are transposed; `gfx938` supports native FP8 MMAC `642.8 TFLOPS`, but un-preshuffled `aiter.gemm_a8w8_opus` currently yields only `49 TFLOPS`; Triton optimal Prefill/Split-K configs invert across `gfx936` vs `gfx938`, so always re-benchmark on target arch).
- **G7 — Explicit MMAC Accumulator Zeroing**: Hardware computes `D = A * B + C` and does not auto-zero accumulators. Always initialize accumulators to `0` before a new output tile.
- **G8 — Never Claim Speedup from a Single PMC Counter**: E09 `BK=16` reduced VGPR by 22% and `SQ_WAIT_INST_LDS` by 29% yet ran 6% slower; E08 `num_warps 4->8` reduced VGPR by 40% yet slowed down slightly as `SQ_WAIT_INST_LDS` jumped +372%. Only unprofiled median timing decides.
- **G9 — PagedAttention `page_size % 64 == 0` on both `gfx936` and `gfx938`**: Verified on both BW100 and BW1101—SGLang default `--page-size 1` and `page_size=16` fail (`RuntimeError` / `VMFault`). Always set `--page-size 64` (SGLang) or `--block-size 64` (vLLM).

## 4. Mandatory 4-Gate Verification Loop

For every candidate optimization, change **one orthogonal variable at a time** and pass all four gates before keeping:

1. **Gate 1 (Correctness)**: Compare against FP32 reference; roll back immediately if max error exceeds dtype tolerance. (Never trust unverified fast timings—e.g. unaligned contiguous MoE GEMM reports large errors.)
2. **Gate 2 (Static ISA Audit)**: Export `.s` via `hipcc -save-temps` or Triton `compiled.asm["amdgcn"]`. Check `.vgpr_count`, `.vgpr_spill_count == 0`, `.sgpr_count`, `.group_segment_fixed_size`, `v_mmac_*`, `global_load_dwordx4`, `ds_read_b128`, and `s_barrier`.
3. **Gate 3 (Unprofiled Timing)**: Measure with warmups and multi-round median HIP Events (`hipprof` disabled). Never report profiler-attached time as performance.
4. **Gate 4 (Independent PMC Diff)**: Capture `hipprof --pmc --pmc-type 3` in a separate process and compare with `diff_hipprof_pmc.py`. Note both kernel-level and end-to-end times (e.g., two-stage Split-K speeds up stage 1 by 74.9% but stage-2 launch overhead can cancel the net gain).

## 5. Remote Container Hygiene (`gfx936` / `gfx938` Hosts)

- Run `hy-smi` first and only target idle (`0%`) HCUs.
- Use `docker run --rm` with `-v /opt/hyhal:/opt/hyhal:ro` and put outputs on a spacious data mount (avoid full root filesystems).
- If a specialized inference image presets `ROCBLAS_TENSILE_LIBPATH`, run `unset ROCBLAS_TENSILE_LIBPATH` before general rocBLAS baselines.
- Always pass `--page-size 64` (SGLang) or `--block-size 64` (vLLM) on both `gfx936` and `gfx938`.
