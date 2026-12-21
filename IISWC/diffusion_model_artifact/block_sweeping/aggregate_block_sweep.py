#!/usr/bin/env python3
"""
Aggregate LLaDA block-size sweep profiling results at input_length=1024.

Produces one combined CSV (block_sweep_in1024_combined.csv) with two model groups:
  - llada          : full-sequence masked diffusion (M = seq_len = 2048, flat compute)
  - llada21_mini   : true block diffusion with KV-cache (M = block_size, compute grows)

For each config reads:
  - *_combined_memory.csv : DRAM throughput [%], time-weighted over GEMM+attention kernels
  - *_sections.csv        : NCU Compute (SM) Throughput [%], time-weighted over GEMM+attention kernels
"""

import csv
import os
import re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

MEMORY_DIR   = str(REPO_ROOT / "nsight_profiling" / "results" / "memory_aggregated")
# Raw per-invocation NCU "sections" CSVs are an intermediate artifact of the
# `ncu --import` step (see nsight_profiling/run_ncu_postprocess.slurm +
# post_processing_scripts/) that is too large to ship in this archive.
# Regenerate it by re-running that pipeline, or point this at your own copy.
SECTIONS_DIR = os.environ.get(
    "NCU_SECTIONS_DIR",
    str(REPO_ROOT / "nsight_profiling" / "results" / "sections_raw"),
)
OUT_PATH     = str(REPO_ROOT / "block_sweeping" / "block_sweep_in1024_combined.csv")

MEMORY_KERNEL_NAMES        = {"gemm_linear", "attention_fwd"}
SECTIONS_KERNEL_SUBSTRINGS = ("nvjet", "flash_fwd", "fmha_cutlass")

MEMORY_SUFFIX  = "_combined_memory.csv"
KERNELS_SUFFIX = "_kernels.csv"
SECTIONS_SUFFIX = "_sections.csv"


def is_llada_original(stem):
    """LLaDA-8B: full-sequence masked diffusion, no KV-cache."""
    s = stem.lower()
    return ("llada" in s
            and "llada21" not in s
            and "_in1024_" in stem
            and "kvcache" not in s
            and "first_block" not in s)


def is_llada21_kvcache(stem):
    """LLaDA2.1-mini: true block diffusion with KV-cache."""
    return "llada21" in stem.lower() and "_in1024_" in stem and "kvcache_last_block" in stem


def collect_stems(directory, suffix):
    result = {}
    for fname in os.listdir(directory):
        if fname.endswith(KERNELS_SUFFIX) or not fname.endswith(suffix):
            continue
        stem = fname[: -len(suffix)]
        result[stem] = os.path.join(directory, fname)
    return result


def weighted_mean(values, weights):
    total_w = sum(weights)
    if total_w == 0:
        return None
    return sum(v * w for v, w in zip(values, weights)) / total_w


def to_seconds(value, unit):
    unit = unit.strip().lower()
    if "us" in unit or "µs" in unit:
        return value * 1e-6
    if "ms" in unit:
        return value * 1e-3
    if "ns" in unit:
        return value * 1e-9
    return value


def process_memory(path):
    dram_col = "SOL::DRAM Throughput [%] | weighted_mean"
    dur_col  = "total_duration [s]"
    dram_vals, durations = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("short_name", "").strip() not in MEMORY_KERNEL_NAMES:
                continue
            try:
                dram_vals.append(float(row[dram_col]))
                durations.append(float(row[dur_col]))
            except (ValueError, KeyError):
                continue
    return weighted_mean(dram_vals, durations)


def process_sections(path):
    by_inv = defaultdict(dict)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            section = row.get("Section Name", "").strip()
            kernel  = row.get("Kernel Name", "")
            if not any(s in kernel for s in SECTIONS_KERNEL_SUBSTRINGS):
                continue
            key = (row.get("ID", ""), kernel)
            metric = row.get("Metric Name", "").strip()
            try:
                val = float(row["Metric Value"].replace(",", ""))
            except (ValueError, KeyError):
                continue
            if section == "GPU Speed Of Light Throughput":
                if metric == "Compute (SM) Throughput":
                    by_inv[key]["compute_pct"] = val
                elif metric == "Duration":
                    by_inv[key]["duration_s"] = to_seconds(val, row.get("Metric Unit", ""))
            elif section == "Memory Workload Analysis":
                if metric == "L2 Hit Rate":
                    by_inv[key]["l2_hit_rate_pct"] = val

    pcts, pct_durs = [], []
    l2_rates, l2_durs = [], []
    for d in by_inv.values():
        if "duration_s" not in d:
            continue
        if "compute_pct" in d:
            pcts.append(d["compute_pct"])
            pct_durs.append(d["duration_s"])
        if "l2_hit_rate_pct" in d:
            l2_rates.append(d["l2_hit_rate_pct"])
            l2_durs.append(d["duration_s"])

    return weighted_mean(pcts, pct_durs), weighted_mean(l2_rates, l2_durs)


def parse_config(stem):
    cfg = {}
    m = re.match(r'^(.+?)_profile_', stem)
    cfg["model"] = m.group(1) if m else stem

    for key, pattern in [
        ("batch_size",    r'_b(\d+)_'),
        ("input_length",  r'_in(\d+)_'),
        ("output_length", r'_out(\d+)_'),
        ("block_size",    r'_block(\d+)_'),
    ]:
        m = re.search(pattern, stem)
        cfg[key] = int(m.group(1)) if m else None

    return cfg


def main():
    memory_files  = collect_stems(MEMORY_DIR,   MEMORY_SUFFIX)
    sections_files = collect_stems(SECTIONS_DIR, SECTIONS_SUFFIX)
    common_stems  = sorted(set(memory_files) & set(sections_files))

    llada_stems   = [s for s in common_stems if is_llada_original(s)]
    llada21_stems = [s for s in common_stems if is_llada21_kvcache(s)]

    print(f"llada (full-sequence):         {len(llada_stems)} stems")
    print(f"llada21_mini (kvcache):        {len(llada21_stems)} stems")

    rows = []
    for stem in llada_stems + llada21_stems:
        cfg        = parse_config(stem)
        dram       = process_memory(memory_files[stem])
        comp, l2   = process_sections(sections_files[stem])
        row  = {k: cfg.get(k) for k in
                ["model", "batch_size", "input_length", "output_length", "block_size"]}
        row["dram_throughput_pct"]    = round(dram, 4) if dram is not None else ""
        row["compute_throughput_pct"] = round(comp, 4) if comp is not None else ""
        row["l2_hit_rate_pct"]        = round(l2,   4) if l2   is not None else ""
        rows.append(row)

    rows.sort(key=lambda r: (r["model"], r["block_size"] or 0))

    fieldnames = ["model", "batch_size", "input_length", "output_length",
                  "block_size", "dram_throughput_pct", "compute_throughput_pct",
                  "l2_hit_rate_pct"]
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {OUT_PATH}")
    for r in rows:
        print(f"  {r['model']:<15} block={r['block_size']:>5}  "
              f"DRAM={r['dram_throughput_pct']:>7}%  compute={r['compute_throughput_pct']:>7}%  "
              f"L2={r['l2_hit_rate_pct']:>7}%")


if __name__ == "__main__":
    main()
