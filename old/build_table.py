"""
Build the Figure 2 input table.

Reads any number of per-model kernel-level CSVs (Nsight Compute roofline
memory exports) and emits a single tidy CSV with one row per input file,
focused on the attention kernel's L1/TEX cache behavior.

To add or remove cases, edit the FILES list below. Each entry is a tuple
of (case_label, path_to_csv). The script does not care how many entries
the list has -- the output CSV will have one row per entry.

Columns retained in the output:
  - case
  - n_invocations          (number of attention kernel launches)
  - total_duration_s       (sum of attention-kernel time, for sanity)
  - L1_hit_rate_pct        (the metric Figure 2 plots)

Aggregation rule:
  Each input CSV has exactly one row per kernel name (e.g., one
  `attention_fwd` row), and that row already holds an
  invocation-weighted mean across all attention launches in the run
  (this is how Nsight's `weighted_mean` columns are produced). So the
  script just selects that row and reads the value directly. If a CSV
  ever contains multiple attention rows (e.g., a model with both
  prefill and decode attention kernels named differently), the script
  falls back to a duration-weighted mean across them.
"""

import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------------
# Configure inputs here. Add/remove rows freely; the rest of the script
# adapts automatically.
# ---------------------------------------------------------------------------
# UPLOADS = Path("/mnt/user-data/uploads")
OUTPUT  = Path("l1_cache_hit_rate_table.csv")

# FILES = [
#     ("Llama3-Prefill", UPLOADS / "llama3_profile_b1_in1024_out1024_prefill_roofline_memory_combined_memory.csv"),
#     ("Llama3-Decode",  UPLOADS / "llama3_profile_b1_in1024_out1024_decode_step512_roofline_memory_combined_memory.csv"),
#     ("Dream",          UPLOADS / "dream_profile_b1_in1024_out1024_steps1024_single_step_roofline_memory_combined_memory.csv"),
#     ("LLaDA",          UPLOADS / "llada_profile_b1_in1024_out1024_steps8_block1024_roofline_memory_combined_memory.csv"),
#     ("LLaDA-2.1-mini", UPLOADS / "llada21_mini_profile_b1_in1024_out1024_block32_target_block15_single_step_roofline_memory_combined_memory.csv"),
# ]

NEW_DIR = Path("/u/fjy3ws/diffusion_model/NsightProfiling/results/memory_aggregated")
FILES = [
    (p.stem.replace("_roofline_memory_combined_memory", ""), p)
    for p in sorted(NEW_DIR.glob("*.csv"))
]

# ---------------------------------------------------------------------------
# Column names from the Nsight Compute export. Centralized so a schema
# change only needs editing here.
# ---------------------------------------------------------------------------
NAME_COL    = "short_name"
INVOC_COL   = "invocations"
DUR_COL     = "total_duration [s]"
L1_COL      = "MemWorkload::L1/TEX Hit Rate [%] | weighted_mean"

# Which kernel name(s) count as attention. Extend this set if a future
# CSV uses a different name (e.g., "flash_attention_fwd").
ATTENTION_KERNEL_NAMES = {"attention_fwd"}


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Duration-weighted mean. Returns NaN if no rows or zero total weight."""
    if len(values) == 0:
        return float("nan")
    w = weights.astype(float)
    if w.sum() == 0:
        return float("nan")
    return float((values.astype(float) * w).sum() / w.sum())


def extract_attention_row(case_label: str, csv_path: Path) -> dict:
    """Pull the attention L1 hit rate from one CSV."""
    df = pd.read_csv(csv_path)
    name = df[NAME_COL].str.lower()
    sub = df[name.isin({n.lower() for n in ATTENTION_KERNEL_NAMES})]

    if len(sub) == 0:
        # No attention kernel found -- emit a row with NaNs so the
        # missing case is visible in the output instead of silently dropped.
        return {
            "case": case_label,
            "n_invocations": 0,
            "total_duration_s": 0.0,
            "L1_hit_rate_pct": float("nan"),
        }

    return {
        "case": case_label,
        "n_invocations": int(sub[INVOC_COL].sum()),
        "total_duration_s": float(sub[DUR_COL].sum()),
        # If exactly one row, this collapses to that row's value.
        # If multiple, duration-weight across them.
        "L1_hit_rate_pct": weighted_mean(sub[L1_COL], sub[DUR_COL]),
    }


rows = [extract_attention_row(label, path) for label, path in FILES]
out = pd.DataFrame(rows)

out["total_duration_s"] = out["total_duration_s"].round(6)
out["L1_hit_rate_pct"]  = out["L1_hit_rate_pct"].round(2)

out.to_csv(OUTPUT, index=False)
print(f"Wrote {OUTPUT} ({len(out)} rows)\n")
print(out.to_string(index=False))