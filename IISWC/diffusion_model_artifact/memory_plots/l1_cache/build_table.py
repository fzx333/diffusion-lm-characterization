"""
Build the Figure 2 input table.

Reads per-invocation Nsight Compute sections CSVs from the raw data directory
and emits a single tidy CSV with one row per profiling case, focused on the
*main* attention kernel's L1/TEX cache hit rate.

Key change from the previous version: the old script read from the
pre-aggregated memory CSVs, which grouped flash_fwd_splitkv_kernel and
flash_fwd_splitkv_combine_kernel together under "attention_fwd". The combine
kernel is a streaming reduction with ~0% L1 reuse and artificially drags down
the duration-weighted mean at sequence lengths where it fires (seq=128 for
DREAM, seq=256 for LLaDA and LLaMA3 prefill). This version reads the raw
per-invocation sections CSVs and excludes the combine kernel explicitly, so
the reported L1 hit rate reflects only the actual attention computation.

Attention kernels included (all pytorch_flash::flash_fwd_* variants):
  pytorch_flash::flash_fwd_kernel                  -- all models at short seq
  pytorch_flash::flash_fwd_splitkv_kernel          -- LLaDA2.1-mini (long seq), LLaMA3 decode
  pytorch_flash::flash_fwd_splitkv_combine_kernel  -- fired alongside splitkv_kernel

Columns in the output:
  case               -- filename stem (identifies model + sequence length)
  n_invocations      -- number of main attention kernel launches captured
  total_duration_us  -- sum of main-kernel durations (microseconds)
  L1_hit_rate_pct    -- duration-weighted mean L1/TEX hit rate (main kernel only)
"""

import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT  = Path("l1_cache_hit_rate_table.csv")
# Raw per-invocation NCU "sections" CSVs (from nsight_profiling's ncu --import
# step) are too large to ship in this archive; regenerate via
# nsight_profiling/run_ncu_postprocess.slurm, or point this at your own copy.
RAW_DIR = Path(os.environ.get(
    "NCU_SECTIONS_DIR",
    str(REPO_ROOT / "nsight_profiling" / "results" / "sections_raw"),
))


def _is_seq_sweep(name: str) -> bool:
    # in32 variants: Dream / LLaDA / LLaDA 2.1 Mini sequence sweeps
    # prefill suffix: LLaMA-3 prefill sequence sweeps (varying input length)
    # Dream in1024+out1024 used as the seq=2048 point (in32+out2016 has bad timing)
    if name == "dream_profile_b1_in1024_out1024_steps32_single_step_roofline_memory_sections.csv":
        return True
    return "_in32_" in name or name.endswith("_prefill_roofline_memory_sections.csv")


FILES = [
    (p.stem.replace("_roofline_memory_sections", ""), p)
    for p in sorted(RAW_DIR.glob("*_roofline_memory_sections.csv"))
    if _is_seq_sweep(p.name)
]

# ---------------------------------------------------------------------------
# Kernel classification
# ---------------------------------------------------------------------------

def is_main_attn(kernel_name: str) -> bool:
    return kernel_name.startswith("void pytorch_flash::flash_fwd_")


# ---------------------------------------------------------------------------
# Per-case extraction
# ---------------------------------------------------------------------------

def extract_from_sections(case_label: str, sections_path: Path) -> dict:
    """
    Read the per-invocation sections CSV and compute a duration-weighted
    L1/TEX hit rate across all main attention kernel invocations.

    The sections CSV has one row per (invocation, metric). We collect
    Duration [us] and L1/TEX Hit Rate [%] for each invocation ID that
    belongs to a main attention kernel, then compute the weighted mean.
    """
    if not sections_path.exists():
        return {
            "case": case_label,
            "n_invocations": 0,
            "total_duration_us": 0.0,
            "L1_hit_rate_pct": float("nan"),
        }

    # Collect per-invocation metrics: {inv_id: {"l1": float, "dur": float}}
    inv_data: dict[str, dict] = {}

    with open(sections_path, newline="") as fh:
        for row in csv.DictReader(fh):
            kname = row.get("Kernel Name", "")
            if not kname or not is_main_attn(kname):
                continue
            inv_id  = row["ID"]
            metric  = row.get("Metric Name", "")
            raw_val = row.get("Metric Value", "").replace(",", "")
            try:
                val = float(raw_val)
            except ValueError:
                continue

            if metric == "L1/TEX Hit Rate":
                inv_data.setdefault(inv_id, {})["l1"] = val
            elif metric == "Duration":
                inv_data.setdefault(inv_id, {})["dur"] = val

    # Keep only invocations that have both metrics
    complete = {k: v for k, v in inv_data.items() if "l1" in v and "dur" in v}

    if not complete:
        return {
            "case": case_label,
            "n_invocations": 0,
            "total_duration_us": 0.0,
            "L1_hit_rate_pct": float("nan"),
        }

    total_dur = sum(v["dur"] for v in complete.values())
    weighted_l1 = (
        sum(v["l1"] * v["dur"] for v in complete.values()) / total_dur
        if total_dur > 0 else float("nan")
    )

    return {
        "case": case_label,
        "n_invocations": len(complete),
        "total_duration_us": round(total_dur, 4),
        "L1_hit_rate_pct": round(weighted_l1, 2),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

rows = []
for case_label, sections_path in FILES:
    rows.append(extract_from_sections(case_label, sections_path))

# Write output
with open(OUTPUT, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=["case", "n_invocations",
                                            "total_duration_us", "L1_hit_rate_pct"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {OUTPUT} ({len(rows)} rows)\n")
col_w = max(len(r["case"]) for r in rows) + 2
header = f"{'case':<{col_w}} {'n_inv':>6}  {'dur_us':>12}  {'L1_%':>8}"
print(header)
print("-" * len(header))
for r in rows:
    print(f"{r['case']:<{col_w}} {r['n_invocations']:>6}  "
          f"{r['total_duration_us']:>12.4f}  {r['L1_hit_rate_pct']:>8.2f}")
