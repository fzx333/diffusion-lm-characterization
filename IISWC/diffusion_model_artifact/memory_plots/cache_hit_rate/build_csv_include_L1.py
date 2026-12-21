"""
Build the Figure 1 input table.

Reads the 5 per-model kernel-level CSVs and emits a single tidy CSV with
15 rows: 5 cases x 3 kernel categories (GEMM, Attention, Elementwise).

Columns retained:
  - MemWorkload::L1/TEX Hit Rate [%] | weighted_mean
  - MemWorkload::L2 Hit Rate [%] | weighted_mean
  - SOL::DRAM Throughput [%] | weighted_mean

Aggregation rule for categories with multiple kernels (Elementwise):
  duration-weighted mean across all matching rows, where the weight is
  the row's `total_duration [s]`. This matches the per-kernel weighting
  Nsight Compute already uses inside each row (weighted_mean across
  invocations), so the final value is a duration-weighted mean across
  invocations of all elementwise variants.
"""

import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UPLOADS = REPO_ROOT / "nsight_profiling" / "results" / "memory_aggregated"
OUTPUT  = Path("memory_utilization_table_include_L1.csv")

# (case_label, filename) -- order is the bar order in the final figure
CASES = [
    ("Llama3-Prefill", "llama3_profile_b1_in2048_out1024_prefill_roofline_memory_combined_memory.csv"),
    ("Llama3-Decode",  "llama3_profile_b1_in1024_out1024_decode_step1024_roofline_memory_combined_memory.csv"),
    ("Dream",          "dream_profile_b1_in1024_out1024_steps32_single_step_roofline_memory_combined_memory.csv"),
    ("LLaDA",          "llada_profile_b1_in1024_out1024_steps8_block1024_roofline_memory_combined_memory.csv"),
    ("LLaDA-2.1-mini", "llada21_mini_profile_b1_in1024_out1024_block32_single_step_roofline_memory_combined_memory.csv"),
]

L1_COL   = "MemWorkload::L1/TEX Hit Rate [%] | weighted_mean"
L2_COL   = "MemWorkload::L2 Hit Rate [%] | weighted_mean"
DRAM_COL = "SOL::DRAM Throughput [%] | weighted_mean"
DUR_COL  = "total_duration [s]"
NAME_COL = "short_name"

def select_category(df: pd.DataFrame, category: str) -> pd.DataFrame:
    """Return the subset of rows belonging to a kernel category."""
    name = df[NAME_COL].str.lower()
    if category == "GEMM":
        # gemm_linear is the only GEMM kernel name in these CSVs
        return df[name == "gemm_linear"]
    if category == "Attention":
        return df[name == "attention_fwd"]
    if category == "Elementwise":
        # Pointwise ops only; excludes reduce/memcat/topk/gather/etc.
        return df[name.str.startswith("elementwise_")]
    raise ValueError(category)

def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Duration-weighted mean. Returns NaN if no rows or zero total weight."""
    if len(values) == 0:
        return float("nan")
    w = weights.astype(float)
    if w.sum() == 0:
        return float("nan")
    return float((values.astype(float) * w).sum() / w.sum())

rows = []
for case_label, filename in CASES:
    path = UPLOADS / filename
    df = pd.read_csv(path)
    for category in ["GEMM", "Attention", "Elementwise"]:
        sub = select_category(df, category)
        rows.append({
            "case": case_label,
            "kernel_category": category,
            "n_kernels": len(sub),
            "total_duration_s": float(sub[DUR_COL].sum()) if len(sub) else 0.0,
            "L1_hit_rate_pct": weighted_mean(sub[L1_COL], sub[DUR_COL]),
            "L2_hit_rate_pct": weighted_mean(sub[L2_COL], sub[DUR_COL]),
            "DRAM_throughput_pct": weighted_mean(sub[DRAM_COL], sub[DUR_COL]),
        })

out = pd.DataFrame(rows)

# Round for readability; keep enough precision for plotting
out["total_duration_s"]    = out["total_duration_s"].round(6)
out["L1_hit_rate_pct"]     = out["L1_hit_rate_pct"].round(2)
out["L2_hit_rate_pct"]     = out["L2_hit_rate_pct"].round(2)
out["DRAM_throughput_pct"] = out["DRAM_throughput_pct"].round(2)

out.to_csv(OUTPUT, index=False)
print(f"Wrote {OUTPUT} ({len(out)} rows)\n")
print(out.to_string(index=False))