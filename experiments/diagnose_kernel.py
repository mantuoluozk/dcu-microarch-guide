"""DCU Roofline, ISA (.s), and hipprof PMC automated diagnostic tool for engineers and AI Agents.

Uses verified BW100 (gfx936) and BW1100 (gfx938) anchors from docs/public/data/dcu-arch-profile.yaml.
Pure Python standard library (zero external dependencies).
"""

import argparse
import json
import re
from pathlib import Path

from diff_hipprof_pmc import summarize_csv

ARCH_DEFAULTS = {
    "gfx936": {
        "product": "BW100",
        "cu_count": 64,
        "warp_size": 64,
        "measured_max_waves_per_cu": 32,
        "nominal_max_waves_per_cu": 40,
        "vgpr_max": 256,
        "vgpr_file_per_simd_kib": 192,
        "sgpr_max": 100,
        "lds_per_cu_bytes": 65536,
        "lds_2block_cliff_bytes": 32768,
        "copy_bw_tb_s": 1.36701,
        "valu_fp32_tflops": 20.21,
        "mmac_fp16_tflops": 333.49,
        "valu_ridge": 14.8,
        "mmac_ridge": 244.0,
        "supports_lit_lts": False,
        "supports_fp8_mmac": False,
    },
    "gfx938": {
        "product": "BW1100",
        "cu_count": 72,
        "warp_size": 64,
        "measured_max_waves_per_cu": None,
        "nominal_max_waves_per_cu": None,
        "vgpr_max": 256,
        "vgpr_file_per_simd_kib": None,
        "sgpr_max": 100,
        "lds_per_cu_bytes": 65536,
        "lds_2block_cliff_bytes": 32768,
        "copy_bw_tb_s": None,
        "valu_fp32_tflops": None,
        "mmac_fp16_tflops": 301.59,
        "valu_ridge": None,
        "mmac_ridge": None,
        "supports_lit_lts": True,
        "supports_fp8_mmac": True,
    },
}


def audit_isa(isa_path):
    text = Path(isa_path).read_text(encoding="utf-8", errors="ignore")

    def max_meta(pattern):
        vals = [int(m.group(1)) for m in re.finditer(pattern, text)]
        return max(vals) if vals else None

    return {
        "file": str(isa_path),
        "vgpr_count": max_meta(r"\.vgpr_count:\s*(\d+)"),
        "vgpr_spill_count": max_meta(r"\.vgpr_spill_count:\s*(\d+)"),
        "sgpr_count": max_meta(r"\.sgpr_count:\s*(\d+)"),
        "sgpr_spill_count": max_meta(r"\.sgpr_spill_count:\s*(\d+)"),
        "lds_bytes": max_meta(r"\.group_segment_fixed_size:\s*(\d+)"),
        "private_bytes": max_meta(r"\.private_segment_fixed_size:\s*(\d+)"),
        "scratch_insts": len(re.findall(r"\bscratch_(?:load|store)\w*", text)),
        "v_mmac_insts": len(re.findall(r"\bv_mmac_\w+", text)),
        "v_mmac_lit_insts": len(re.findall(r"\bv_mmac_\w*lit\w*", text)),
        "v_mmac_fp8_insts": len(re.findall(r"\bv_mmac_\w*fp8\w*", text)),
        "load_dwordx4": len(re.findall(r"\b(?:global|buffer)_load_dwordx4\b", text)),
        "ds_read_b128": len(re.findall(r"\bds_read_b128\b", text)),
        "s_barrier": len(re.findall(r"\bs_barrier\b", text)),
        "shuffle_or_dpp": len(re.findall(r"\b(?:ds_bpermute|v_perm\w*)\b|_dpp\b", text)),
        "nontemporal_glc_slc": len(re.findall(r"\bglc\b.*\bslc\b|\bslc\b.*\bglc\b", text)),
    }


def diagnose(arch_key, flops=None, byte_vol=None, time_ms=None, block_size=None, grid_blocks=None, isa_info=None, pmc_info=None, expect_mmac=False):
    spec = ARCH_DEFAULTS[arch_key]
    report = {
        "arch": arch_key,
        "product": spec["product"],
        "roofline": None,
        "isa": isa_info,
        "pmc": pmc_info,
        "guardrail_alerts": [],
        "recommendations": [],
    }

    alerts = report["guardrail_alerts"]
    recs = report["recommendations"]

    # 1. Roofline analysis
    if flops is not None and byte_vol is not None and byte_vol > 0:
        ai = flops / byte_vol
        roof = {"flops": flops, "bytes": byte_vol, "arithmetic_intensity_flops_per_byte": round(ai, 3)}
        if time_ms is not None and time_ms > 0:
            t_sec = time_ms * 1e-3
            roof["time_ms"] = time_ms
            roof["achieved_tflops"] = round(flops / t_sec / 1e12, 3)
            roof["achieved_gb_s"] = round(byte_vol / t_sec / 1e9, 2)
        if spec["mmac_ridge"] is not None:
            if expect_mmac or ai >= spec["valu_ridge"]:
                ridge = spec["mmac_ridge"]
                regime = "Compute-bound (MMAC)" if ai >= ridge else "Memory-bound (left of MMAC ridge)"
            else:
                ridge = spec["valu_ridge"]
                regime = "Compute-bound (VALU)" if ai >= ridge else "Memory-bound (left of VALU ridge)"
            roof["reference_ridge"] = ridge
            roof["regime"] = regime
            if "Memory-bound" in regime:
                recs.append("Operator is Memory-bound: prioritize kernel fusion (eliminate HBM round-trips), coalesced 128-bit float4 loads, and Split-K / quantization for narrow Decode GEMM.")
            else:
                recs.append("Operator is Compute-bound: verify v_mmac generation, LDS XOR Swizzle, double-buffering (<=32 KiB cliff), register blocking, and GROUP_M for L2 reuse.")
        if time_ms is not None and time_ms < 0.01:
            alerts.append(f"[LAUNCH] Kernel time {time_ms*1e3:.2f} us is near BW100 ~3 us launch overhead; prioritize operator fusion or HIP Graph.")
        report["roofline"] = roof

    # 2. Launch geometry guardrails
    if block_size is not None and block_size % spec["warp_size"] != 0:
        alerts.append(f"[G3] block_size={block_size} is not a multiple of Wave64 (BW100 block=65 slows 2.21x).")
    if grid_blocks is not None and spec["cu_count"]:
        rem = grid_blocks % spec["cu_count"]
        if grid_blocks < spec["cu_count"]:
            alerts.append(f"[UNDERFILL] grid_blocks={grid_blocks} < {spec['cu_count']} CUs; consider Split-K / Split-KV to saturate all CUs.")
        elif rem > 0 and grid_blocks < spec["cu_count"] * 4 and rem <= spec["cu_count"] // 4:
            alerts.append(f"[WAVE_QUANT] grid_blocks={grid_blocks} leaves a small tail wave ({rem} blocks on {spec['cu_count']} CUs; BW100 64->65 slows 1.89x).")

    # 3. ISA audit
    if isa_info:
        spill = isa_info.get("vgpr_spill_count") or 0
        priv = isa_info.get("private_bytes") or 0
        if spill > 0 or isa_info.get("scratch_insts", 0) > 0 or priv > 0:
            alerts.append(f"[G1] Register spill / Scratch usage detected (vgpr_spill={spill}, private_bytes={priv}, scratch_insts={isa_info.get('scratch_insts')}).")
            recs.append("Eliminate VGPR spill first (reduce accumulator tile / unroll / remove restrictive __launch_bounds__).")
        if (isa_info.get("sgpr_count") or 0) >= 96:
            alerts.append(f"[SGPR] sgpr_count={isa_info['sgpr_count']} near 100 limit (overflows into VGPR on gfx936).")
        lds = isa_info.get("lds_bytes") or 0
        if lds > spec["lds_2block_cliff_bytes"]:
            alerts.append(f"[G4] Static LDS={lds} B exceeds 32 KiB 2-block/CU cliff (drops to 1 block/CU; BW100 double-buffer probe slows 1.75x).")
            recs.append("If LDS exceeded 32 KiB due to Padding, switch to zero-overhead XOR Swizzle.")
        if expect_mmac and isa_info.get("v_mmac_insts", 0) == 0:
            alerts.append("[G6] Expected matrix kernel but zero v_mmac_* instructions found in .s; verify dtype/shape alignment and target arch.")
        if not spec["supports_lit_lts"] and isa_info.get("v_mmac_lit_insts", 0) > 0:
            alerts.append(f"[G6] Target {arch_key} does not support *_lit_lts instructions.")
        if not spec["supports_fp8_mmac"] and isa_info.get("v_mmac_fp8_insts", 0) > 0:
            alerts.append(f"[G6] Target {arch_key} does not support native FP8 MMAC.")

    # 4. PMC audit
    if pmc_info:
        if (pmc_info.get("scr") or 0) > 0:
            alerts.append(f"[G1] PMC reports scr={pmc_info['scr']} B (>0). Must reduce VGPR spill to 0.")
        if (pmc_info.get("lds") or 0) > spec["lds_2block_cliff_bytes"]:
            alerts.append(f"[G4] PMC reports lds={pmc_info['lds']} B (>32 KiB cliff; max 1 block/CU).")
        if (pmc_info.get("wgr") or 0) and pmc_info["wgr"] % 64 != 0:
            alerts.append(f"[G3] PMC reports wgr={pmc_info['wgr']} (not multiple of 64).")
        bc = pmc_info.get("SQ_LDS_BANK_CONFLICT") or 0
        lds_inst = pmc_info.get("SQ_INSTS_LDS") or 0
        if bc > 0 and lds_inst > 0 and (bc / lds_inst) > 0.5:
            alerts.append(f"[LDS_CONFLICT] High LDS bank conflict ratio ({bc/lds_inst:.2f} conflicts/LDS inst).")
            recs.append("Apply XOR Swizzle (preferred near 32 KiB) or Padding to eliminate 32-bank conflicts.")
        hit_rate = pmc_info.get("TCC_HIT_RATE_PCT")
        if hit_rate is not None and hit_rate < 75.0:
            recs.append(f"L2 TCC hit rate is {hit_rate:.1f}% (<75%): consider GROUP_M tile swizzling (GEMM) or __builtin_nontemporal_load for cold streaming weights.")

    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=sorted(ARCH_DEFAULTS), default="gfx936")
    parser.add_argument("--flops", type=float, help="Total logical FLOPs")
    parser.add_argument("--bytes", type=float, dest="byte_vol", help="Minimum logical read+write bytes")
    parser.add_argument("--time-ms", type=float, help="Unprofiled median kernel runtime in ms")
    parser.add_argument("--block-size", type=int, help="Threads per block")
    parser.add_argument("--grid-blocks", type=int, help="Total blocks launched")
    parser.add_argument("--isa", help="Path to exported AMDGCN .s file")
    parser.add_argument("--pmc", help="Path to hipprof --pmc CSV file")
    parser.add_argument("--kernel", help="Kernel name substring for PMC filtering")
    parser.add_argument("--expect-mmac", action="store_true", help="Flag kernel as matrix compute expected to use v_mmac")
    parser.add_argument("--json", action="store_true", help="Emit JSON output for AI Agent pipelines")
    args = parser.parse_args()

    isa_info = audit_isa(args.isa) if args.isa else None
    pmc_info = summarize_csv(args.pmc, args.kernel) if args.pmc else None
    report = diagnose(
        args.arch,
        flops=args.flops,
        byte_vol=args.byte_vol,
        time_ms=args.time_ms,
        block_size=args.block_size,
        grid_blocks=args.grid_blocks,
        isa_info=isa_info,
        pmc_info=pmc_info,
        expect_mmac=args.expect_mmac,
    )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print(f"=== DCU Microarch Diagnostic ({report['product']} / {report['arch']}) ===")
    if report["roofline"]:
        r = report["roofline"]
        print(f"Roofline: AI={r['arithmetic_intensity_flops_per_byte']} FLOPs/B"
              + (f" | {r.get('achieved_tflops')} TFLOPS | {r.get('achieved_gb_s')} GB/s" if "achieved_tflops" in r else "")
              + (f" | {r.get('regime')} (ridge={r.get('reference_ridge')})" if "regime" in r else ""))
    if isa_info:
        print(f"ISA ({isa_info['file']}): vgpr={isa_info['vgpr_count']} (spill={isa_info['vgpr_spill_count']}), "
              f"sgpr={isa_info['sgpr_count']}, lds={isa_info['lds_bytes']} B, "
              f"v_mmac={isa_info['v_mmac_insts']}, dwordx4={isa_info['load_dwordx4']}, "
              f"ds_b128={isa_info['ds_read_b128']}, barriers={isa_info['s_barrier']}")
    if pmc_info:
        print(f"PMC ({pmc_info['kernel']}): dur={pmc_info['duration_us']:.2f} us, "
              f"vgpr={pmc_info['arch_vgpr']}, sgpr={pmc_info['sgpr']}, lds={pmc_info['lds']} B, scr={pmc_info['scr']} B, "
              f"LDS_BC={pmc_info['SQ_LDS_BANK_CONFLICT']}, WAIT_LDS={pmc_info['SQ_WAIT_INST_LDS']}, "
              f"TCC_HIT={pmc_info['TCC_HIT_RATE_PCT'] or 0:.2f}%")
    if report["guardrail_alerts"]:
        print("\nGuardrail Alerts:")
        for a in report["guardrail_alerts"]:
            print("  - " + a)
    if report["recommendations"]:
        print("\nRecommended Actions:")
        for rec in report["recommendations"]:
            print("  - " + rec)
    if not report["guardrail_alerts"]:
        print("\nGuardrail Alerts: none triggered.")


if __name__ == "__main__":
    main()
