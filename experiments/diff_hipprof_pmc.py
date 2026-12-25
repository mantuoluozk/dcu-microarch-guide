"""Compare two hipprof PMC CSV captures (before vs after) with DCU guardrail checks."""

import argparse
import csv
from collections import defaultdict
from statistics import mean

RESOURCE_COLUMNS = ("grd", "wgr", "lds", "scr", "arch_vgpr", "accum_vgpr", "sgpr")
COUNTER_COLUMNS = (
    "GRBM_GUI_ACTIVE",
    "SQ_INSTS_VALU",
    "SQ_INSTS_LDS",
    "SQ_INSTS_VMEM_RD",
    "SQ_INSTS_VMEM_WR",
    "SQ_LDS_BANK_CONFLICT",
    "SQ_WAIT_INST_LDS",
)


def integer(value):
    return int(value) if value and value.strip() else None


def channel_total(row, prefix):
    cols = [v for k, v in row.items() if k.startswith(prefix + "[")]
    if not cols:
        return integer(row.get(prefix))
    vals = [integer(v) for v in cols]
    return sum(vals) if all(v is not None for v in vals) else None


def available_mean(values):
    vals = list(values)
    return mean(vals) if vals and all(v is not None for v in vals) else None


def summarize_csv(csv_file, kernel_filter=None, sample_last=5):
    grouped = defaultdict(list)
    with open(csv_file, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"KernelName", "BeginNs", "EndNs"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{csv_file}: missing required columns {required - set(reader.fieldnames or ())}")
        for row in reader:
            name = row["KernelName"]
            if kernel_filter and kernel_filter not in name:
                continue
            key = (name, *(row.get(c) for c in RESOURCE_COLUMNS))
            grouped[key].append(row)

    if not grouped:
        raise ValueError(f"{csv_file}: no matching dispatches (kernel={kernel_filter!r})")

    # Pick the group with the largest dispatch count when multiple exist
    key, rows = max(grouped.items(), key=lambda item: len(item[1]))
    sample = rows[-sample_last:]

    def avg(col):
        return available_mean(integer(r.get(col)) for r in sample)

    def avg_ch(prefix):
        return available_mean(channel_total(r, prefix) for r in sample)

    duration_us = mean((int(r["EndNs"]) - int(r["BeginNs"])) / 1e3 for r in sample)
    hits = avg_ch("TCC_HIT")
    misses = avg_ch("TCC_MISS")
    hit_rate = (100.0 * hits / (hits + misses)) if (hits is not None and misses is not None and (hits + misses) > 0) else None

    result = {
        "kernel": key[0],
        "calls": len(rows),
        "sampled": len(sample),
        "duration_us": duration_us,
        "TCC_HIT": hits,
        "TCC_MISS": misses,
        "TCC_HIT_RATE_PCT": hit_rate,
        "TCP_TA_DATA_STALL": avg_ch("TCP_TCP_TA_DATA_STALL_CYCLES"),
    }
    for col, val in zip(RESOURCE_COLUMNS, key[1:]):
        result[col] = integer(val)
    for col in COUNTER_COLUMNS:
        result[col] = avg(col)
    return result


def fmt_num(val, decimals=1):
    return "N/A" if val is None else f"{val:,.{decimals}f}"


def fmt_delta(before, after, decimals=1):
    if before is None or after is None:
        return "N/A"
    diff = after - before
    pct = f" ({diff / before * 100:+.1f}%)" if before != 0 else ""
    return f"{diff:+,.{decimals}f}{pct}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before_csv", help="Baseline hipprof PMC CSV")
    parser.add_argument("after_csv", help="Candidate hipprof PMC CSV")
    parser.add_argument("--kernel", help="Substring filter for both CSVs")
    parser.add_argument("--before-kernel", help="Substring filter for baseline CSV")
    parser.add_argument("--after-kernel", help="Substring filter for candidate CSV")
    parser.add_argument("--sample-last", type=int, default=5, help="Trailing dispatches to average (default: 5)")
    args = parser.parse_args()

    b = summarize_csv(args.before_csv, args.before_kernel or args.kernel, args.sample_last)
    a = summarize_csv(args.after_csv, args.after_kernel or args.kernel, args.sample_last)

    print(f"=== hipprof PMC Diff (last {args.sample_last} dispatches) ===")
    print(f"Before: {b['kernel']} (calls={b['calls']})")
    print(f"After : {a['kernel']} (calls={a['calls']})\n")

    rows = [
        ("Avg Kernel Time (us)", "duration_us", 2),
        ("grd", "grd", 0),
        ("wgr", "wgr", 0),
        ("lds (B)", "lds", 0),
        ("scr (B)", "scr", 0),
        ("arch_vgpr", "arch_vgpr", 0),
        ("sgpr", "sgpr", 0),
        ("GRBM_GUI_ACTIVE", "GRBM_GUI_ACTIVE", 1),
        ("SQ_INSTS_VALU", "SQ_INSTS_VALU", 1),
        ("SQ_INSTS_LDS", "SQ_INSTS_LDS", 1),
        ("SQ_INSTS_VMEM_RD", "SQ_INSTS_VMEM_RD", 1),
        ("SQ_INSTS_VMEM_WR", "SQ_INSTS_VMEM_WR", 1),
        ("SQ_LDS_BANK_CONFLICT", "SQ_LDS_BANK_CONFLICT", 1),
        ("SQ_WAIT_INST_LDS", "SQ_WAIT_INST_LDS", 1),
        ("TCC_HIT", "TCC_HIT", 1),
        ("TCC_MISS", "TCC_MISS", 1),
        ("TCC_HIT_RATE (%)", "TCC_HIT_RATE_PCT", 2),
        ("TCP_TA_DATA_STALL", "TCP_TA_DATA_STALL", 1),
    ]

    print(f"{'Metric':<24s} | {'Before':>14s} | {'After':>14s} | {'Delta':>22s}")
    print("-" * 83)
    for label, key, dec in rows:
        print(f"{label:<24s} | {fmt_num(b.get(key), dec):>14s} | {fmt_num(a.get(key), dec):>14s} | {fmt_delta(b.get(key), a.get(key), dec):>22s}")

    # Automated DCU Guardrail Alerts
    alerts = []
    if (a.get("scr") or 0) > 0:
        alerts.append(f"[G1 ALERT] Candidate reports scr={a['scr']} B (>0). Check .vgpr_spill_count immediately.")
    if (a.get("lds") or 0) > 32768 and (b.get("lds") or 0) <= 32768:
        alerts.append(f"[G4 ALERT] Candidate LDS crossed 32 KiB cliff ({b.get('lds')} -> {a.get('lds')} B); CU residency drops 2->1 block.")
    if (a.get("wgr") or 0) % 64 != 0 and a.get("wgr"):
        alerts.append(f"[G3 ALERT] Workgroup size wgr={a['wgr']} is not a multiple of 64 (Wave64).")
    if (a.get("sgpr") or 0) >= 96:
        alerts.append(f"[SGPR ALERT] sgpr={a['sgpr']} approaches gfx936 hard limit (100); overflow spills to VGPR.")
    if a["duration_us"] > b["duration_us"] and (
        (a.get("SQ_WAIT_INST_LDS") is not None and b.get("SQ_WAIT_INST_LDS") is not None and a["SQ_WAIT_INST_LDS"] < b["SQ_WAIT_INST_LDS"])
        or (a.get("arch_vgpr") is not None and b.get("arch_vgpr") is not None and a["arch_vgpr"] < b["arch_vgpr"])
    ):
        alerts.append("[G8 NOTICE] Some resource/wait counters decreased while PMC duration increased; verify with unprofiled HIP Event timing before keeping.")

    if alerts:
        print("\n=== Guardrail Diagnostics ===")
        for msg in alerts:
            print("  " + msg)


if __name__ == "__main__":
    main()
