"""
Split an NSight Compute per-invocation summary into two task-focused,
aggregated, compact files:
  - <roofline_dir>/<stem>_roofline.csv + _kernels.csv
  - <memory_dir>/<stem>_memory.csv     + _kernels.csv

What this script does (in order):
  1. Reads the per-invocation summary CSV from summarize_ncu.py.
  2. Shortens every kernel name to a readable label. Elementwise kernels
     (PyTorch's elementwise/vectorized_elementwise/unrolled_elementwise
     variants) are categorized by their actual operation: mul, add, copy,
     neg, rsqrt, pow, silu, sin, cos, or 'other'. Different ops have
     different compute/memory patterns so they are NOT lumped into a single
     'elementwise' row -- each op category is its own logical kernel.
     The full original kernel name is preserved in the kernel lookup file.
  3. Aggregates by the short label: one row per logical kernel, with
     sum/mean/std/min/max/count for every metric, plus duration-weighted
     mean for rate/fraction metrics. Because this script aggregates over
     raw per-invocation data (not over already-aggregated rows), an
     'elementwise_mul' row's sum/mean/std is computed over all invocations
     of every kernel that was categorized as mul -- mathematically correct.
  4. Selects roofline-relevant and memory-relevant columns separately and
     writes them to the two output directories. Shared columns (Duration,
     SOL throughput percentages) are duplicated so each file is self-contained.
  5. Writes a kernel lookup CSV alongside each output mapping short_name
     back to the list of full kernel names and total invocations.

Occupancy and launch-config columns are dropped from both outputs. If you
need them, use the full summary CSV.
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Column groups -- same split as split_ncu.py, kept as prefixes so they match
# "SOL::Duration [s]" etc. regardless of the unit suffix.
# ---------------------------------------------------------------------------

ROOFLINE_COLUMNS = [
    "SOL::Duration",
    "SOL::Elapsed Cycles",
    "SOL::SM Active Cycles",
    "SOL::DRAM Frequency",
    "SOL::SM Frequency",
    "SOL::Compute (SM) Throughput",
    "SOL::DRAM Throughput",
    "SOL::Memory Throughput",
    "SOL::L1/TEX Cache Throughput",
    "SOL::L2 Cache Throughput",
]

MEMORY_COLUMNS = [
    "SOL::Duration",                          # duplicated: time base
    "SOL::Memory Throughput",                 # duplicated: SOL context
    "SOL::DRAM Throughput",                   # duplicated: SOL context
    "SOL::L1/TEX Cache Throughput",           # duplicated: SOL context
    "SOL::L2 Cache Throughput",               # duplicated: SOL context
    "MemWorkload::Memory Throughput",
    "MemWorkload::Mem Busy",
    "MemWorkload::Max Bandwidth",
    "MemWorkload::Mem Pipes Busy",
    "MemWorkload::L1/TEX Hit Rate",
    "MemWorkload::L2 Hit Rate",
    "MemWorkload::L2 Compression Success Rate",
    "MemWorkload::L2 Compression Ratio",
    "MemWorkload::L2 Compression Input Sectors",
]

# Stats to compute for every numeric metric.
STATS = ["sum", "mean", "std", "min", "max", "count"]

# Metrics whose unit indicates a rate or fraction -- these get an additional
# duration-weighted mean. Detected by unit substring in the column name.
RATE_UNIT_MARKERS = ["[%]", "[byte/s]", "[Hz]", "[cycle]"]

DURATION_COL_PREFIX = "SOL::Duration"        # resolved to full name at runtime


# ---------------------------------------------------------------------------
# Kernel name shortening / categorization
# ---------------------------------------------------------------------------
# Three "elementwise template" kernel families in PyTorch, all of which have
# an inner functor or named kernel that identifies the actual op.
ELEMENTWISE_PREFIXES = (
    "void at::elementwise_kernel",
    "void at::vectorized_elementwise_kernel",
    "void at::unrolled_elementwise_kernel",
)


def _extract_elementwise_op(kernel_name: str) -> str:
    """
    Return a short op tag for an elementwise kernel, e.g. 'mul', 'add', 'copy',
    'silu', 'rsqrt', etc. Falls back to 'other' if no pattern matches -- this
    means the categorization is conservative: unknown kernels form their own
    bucket instead of being silently lumped with a known one.
    """
    # --- binary ops via BinaryFunctor<..., binary_internal::<Op>Functor<...>>
    m = re.search(r"binary_internal::(\w+)Functor", kernel_name)
    if m:
        op = m.group(1).lower()  # 'Mul' -> 'mul'
        return op

    # --- CUDAFunctor_<op> (unparameterised binary ops) and CUDAFunctorOnSelf_<op>
    m = re.search(r"CUDAFunctor(?:OnSelf)?_(\w+?)[<,>]", kernel_name)
    if m:
        return m.group(1).lower()

    # --- Named <op>_kernel_cuda functions (direct_copy, bfloat16_copy, rsqrt, neg, cos, sin, ...)
    # Normalize copy variants to a single 'copy' category: direct_copy and
    # bfloat16_copy have the same memory pattern (load+store, one element per
    # lane), only the element type differs. Keeping them separate would
    # fragment the 'copy' bucket unhelpfully.
    m = re.search(r"at::(?:<unnamed>::)?(\w+)_kernel_cuda", kernel_name)
    if m:
        op = m.group(1)
        if op.endswith("_copy"):
            return "copy"
        return op.lower()

    # --- Named <op>_kernel_impl (e.g. pow_tensor_scalar_kernel_impl)
    m = re.search(r"at::(?:<unnamed>::)?(\w+?)_tensor_\w+_kernel_impl", kernel_name)
    if m:
        return m.group(1).lower()
    m = re.search(r"at::(?:<unnamed>::)?(\w+?)_kernel_impl", kernel_name)
    if m:
        return m.group(1).lower()

    # --- Named <op>_kernel (e.g. silu_kernel). We iterate all matches because
    # the outer wrapper name also matches this pattern (e.g.
    # 'vectorized_elementwise_kernel'); we want the first *meaningful* hit.
    for m in re.finditer(r"at::(?:<unnamed>::)?(\w+)_kernel(?![_a-zA-Z])", kernel_name):
        op = m.group(1)
        if op not in {
            "vectorized_elementwise", "elementwise", "unrolled_elementwise",
            "reduce", "gpu"
        }:
            return op.lower()

    return "other"


def shorten_kernel_name(kernel_name: str) -> str:
    """
    Return a short, human-readable label for a kernel name.

    Elementwise kernels get labels like 'elementwise_mul', 'elementwise_silu'.
    Other kernels get their leading identifier (up to the first '<' or '(')
    which is usually short and recognizable: 'nvjet_tst_192x192_64x4_...',
    'pytorch_flash::flash_fwd_kernel', 'at::reduce_kernel', etc.
    """
    if kernel_name.startswith(ELEMENTWISE_PREFIXES):
        return f"elementwise_{_extract_elementwise_op(kernel_name)}"

    # Strip a leading "void " for readability.
    name = kernel_name
    if name.startswith("void "):
        name = name[5:]

    # Handle <unnamed> as a namespace component: it's a real identifier
    # that appears inside '<>' but is part of the name, not a template arg.
    # Replace it with a marker, do the truncation, then restore.
    name = name.replace("<unnamed>", "§UNNAMED§")
    m = re.match(r"[^<(]+", name)
    short = m.group(0).strip() if m else name
    short = short.replace("§UNNAMED§", "<unnamed>")
    # Trim trailing '::' if the function name ended in one (e.g. namespace-only match)
    short = short.rstrip(":")
    return short


def is_rate_metric(col: str) -> bool:
    return any(m in col for m in RATE_UNIT_MARKERS)


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna()
    if not mask.any():
        return float("nan")
    v = values[mask].to_numpy(dtype=float)
    w = weights[mask].to_numpy(dtype=float)
    total = w.sum()
    if total == 0:
        return float("nan")
    return float((v * w).sum() / total)


def select_columns(df: pd.DataFrame, wanted_prefixes):
    """Return list of df columns matching any prefix, and the list of
    prefixes that matched nothing."""
    selected = []
    missing = []
    for prefix in wanted_prefixes:
        matches = [c for c in df.columns
                   if c == prefix or c.startswith(prefix + " [")]
        if not matches:
            missing.append(prefix)
        else:
            selected.extend(matches)
    return selected, missing


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_by_short_name(df: pd.DataFrame, metric_cols, duration_col):
    """
    Aggregate per-invocation rows grouped by 'short_name'.
    Returns a DataFrame with one row per short_name, columns = metric | stat.
    """
    # Standard stats.
    grouped = df.groupby("short_name", sort=False)[metric_cols].agg(STATS)
    grouped.columns = [f"{metric} | {stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()

    # Duration-weighted mean for rate/fraction metrics.
    rate_metrics = [c for c in metric_cols if is_rate_metric(c)]
    weighted_rows = []
    for sname, sub in df.groupby("short_name", sort=False):
        w = sub[duration_col]
        row = {"short_name": sname}
        for c in rate_metrics:
            row[f"{c} | weighted_mean"] = weighted_mean(sub[c], w)
        weighted_rows.append(row)
    if weighted_rows:
        weighted = pd.DataFrame(weighted_rows)
        grouped = grouped.merge(weighted, on="short_name", how="left")

    # Convenience columns.
    dur_sum = f"{duration_col} | sum"
    dur_count = f"{duration_col} | count"
    grouped.insert(1, "invocations", grouped[dur_count].astype(int))
    grouped.insert(2, "total_duration [s]", grouped[dur_sum])
    total = grouped[dur_sum].sum()
    grouped.insert(3, "pct_of_total_time [%]",
                   100.0 * grouped[dur_sum] / total if total > 0 else 0.0)

    # Sort by wall-clock time desc.
    grouped = grouped.sort_values("total_duration [s]",
                                   ascending=False).reset_index(drop=True)

    # Stable column order: id + summary first, then metrics grouped by name.
    leading = ["short_name", "invocations",
               "total_duration [s]", "pct_of_total_time [%]"]
    stat_order = {s: i for i, s in enumerate(STATS + ["weighted_mean"])}

    def sort_key(col):
        if " | " in col:
            metric, stat = col.rsplit(" | ", 1)
            return (metric, stat_order.get(stat, 99))
        return (col, 0)

    remaining = sorted([c for c in grouped.columns if c not in leading],
                       key=sort_key)
    return grouped[leading + remaining]


def build_kernel_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Map each short_name to the list of full kernel names it covers."""
    rows = []
    for sname, sub in df.groupby("short_name", sort=False):
        full_names = sorted(sub["Kernel Name"].unique())
        rows.append({
            "short_name": sname,
            "invocations": len(sub),
            "variants": len(full_names),
            "full_kernel_names": " | ".join(full_names),
        })
    return pd.DataFrame(rows).sort_values("invocations",
                                           ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process(input_path: Path, roofline_dir: Path, memory_dir: Path):
    print(f"[1/5] Reading {input_path.name} ...", file=sys.stderr)
    df = pd.read_csv(input_path)

    # Fail fast on common input mistakes.
    raw_ncu_markers = {"Section Name", "Metric Name", "Metric Unit", "Metric Value"}
    if raw_ncu_markers.issubset(df.columns):
        print(
            "ERROR: this looks like a raw NSight Compute CSV, not the\n"
            "per-invocation summary this script expects.\n\n"
            "Run summarize_ncu.py first:\n"
            f"    python summarize_ncu.py {input_path.name}",
            file=sys.stderr,
        )
        sys.exit(2)
    if "Kernel Name" not in df.columns:
        print("ERROR: input is missing 'Kernel Name' column.", file=sys.stderr)
        sys.exit(2)

    # Resolve duration column (needs the unit suffix).
    dur_matches = [c for c in df.columns if c.startswith(DURATION_COL_PREFIX + " [")]
    if not dur_matches:
        print(f"ERROR: could not find a '{DURATION_COL_PREFIX}' column.",
              file=sys.stderr)
        sys.exit(2)
    duration_col = dur_matches[0]

    # ---- Shorten / categorize kernel names --------------------------------
    print(f"[2/5] Categorizing kernel names ...", file=sys.stderr)
    df["short_name"] = df["Kernel Name"].map(shorten_kernel_name)
    n_unique_full = df["Kernel Name"].nunique()
    n_unique_short = df["short_name"].nunique()
    print(f"    {n_unique_full} unique full names -> {n_unique_short} "
          f"logical kernels after elementwise categorization",
          file=sys.stderr)

    # ---- Split column sets ------------------------------------------------
    rf_cols, rf_missing = select_columns(df, ROOFLINE_COLUMNS)
    mem_cols, mem_missing = select_columns(df, MEMORY_COLUMNS)
    if rf_missing:
        print(f"    WARNING: roofline cols not found: {rf_missing}",
              file=sys.stderr)
    if mem_missing:
        print(f"    WARNING: memory cols not found: {mem_missing}",
              file=sys.stderr)

    stem = input_path.stem
    if stem.endswith("_summary"):
        stem = stem[:-len("_summary")]

    # ---- Roofline output --------------------------------------------------
    print(f"[3/5] Aggregating roofline view ...", file=sys.stderr)
    rf_df = df[["Kernel Name", "short_name"] + rf_cols].copy()
    # Coerce metric cols to numeric.
    for c in rf_cols:
        rf_df[c] = pd.to_numeric(rf_df[c], errors="coerce")
    rf_agg = aggregate_by_short_name(rf_df, rf_cols, duration_col)
    rf_lookup = build_kernel_lookup(rf_df)

    roofline_dir.mkdir(parents=True, exist_ok=True)
    rf_out = roofline_dir / f"{stem}_roofline.csv"
    rf_lookup_out = roofline_dir / f"{stem}_roofline_kernels.csv"
    rf_agg.to_csv(rf_out, index=False)
    rf_lookup.to_csv(rf_lookup_out, index=False)
    print(f"    -> {rf_out}  ({len(rf_agg)} rows, {len(rf_agg.columns)} cols)",
          file=sys.stderr)
    print(f"    -> {rf_lookup_out}  ({len(rf_lookup)} kernel categories)",
          file=sys.stderr)

    # ---- Memory output ----------------------------------------------------
    print(f"[4/5] Aggregating memory view ...", file=sys.stderr)
    mem_df = df[["Kernel Name", "short_name"] + mem_cols].copy()
    for c in mem_cols:
        mem_df[c] = pd.to_numeric(mem_df[c], errors="coerce")
    mem_agg = aggregate_by_short_name(mem_df, mem_cols, duration_col)
    mem_lookup = build_kernel_lookup(mem_df)

    memory_dir.mkdir(parents=True, exist_ok=True)
    mem_out = memory_dir / f"{stem}_memory.csv"
    mem_lookup_out = memory_dir / f"{stem}_memory_kernels.csv"
    mem_agg.to_csv(mem_out, index=False)
    mem_lookup.to_csv(mem_lookup_out, index=False)
    print(f"    -> {mem_out}  ({len(mem_agg)} rows, {len(mem_agg.columns)} cols)",
          file=sys.stderr)
    print(f"    -> {mem_lookup_out}  ({len(mem_lookup)} kernel categories)",
          file=sys.stderr)

    print(f"[5/5] Done.", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("inputs", nargs="+", type=Path,
                    help="Per-invocation summary CSV(s) from summarize_ncu.py")
    ap.add_argument("--roofline-dir", type=Path, default=Path("./roofline"),
                    help="Output directory for roofline files (default: ./roofline)")
    ap.add_argument("--memory-dir", type=Path, default=Path("./memory"),
                    help="Output directory for memory files (default: ./memory)")
    args = ap.parse_args()

    for p in args.inputs:
        if not p.exists():
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            sys.exit(1)
        process(p, args.roofline_dir, args.memory_dir)


if __name__ == "__main__":
    main()