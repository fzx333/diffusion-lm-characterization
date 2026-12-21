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
  3. Groups non-elementwise kernels that are tile/variant expansions of the
     same logical operation into a single row. Specifically:
       - All nvjet_tst_* GEMM tile variants  -> "gemm_linear"
       - All pytorch_flash / fmha_cutlass* attention kernels -> "attention_fwd"
         (flash_fwd_splitkv_kernel and flash_fwd_splitkv_combine_kernel are
          kept together as they are both parts of the same split-KV attention;
          fmha_cutlassF_* from older Flash Attention builds also folds here)
       - CatArrayBatchedCopy* variants       -> "memory_cat"
       - DeviceRadixSort*, radixSortKVInPlace, bitonicSortKVInPlace,
         sbtopk::gatherTopK, _scatter_gather_elementwise_kernel,
         index_elementwise_kernel, fill_reverse_indices_kernel -> "topk_sampling"
       - sm80_xmma_gemm_* and cutlass::Kernel2 and cublasLt::splitKreduce_kernel
                                             -> "gemm_linear"
         (these are GEMM kernels launched by cuBLAS/cuBLASLt for shapes that
          fall outside the nvjet tile grid, e.g. very small or FP32 GEMMs)
     All other non-elementwise kernels keep their shortened name unchanged.
  4. Aggregates by the short label: one row per logical kernel, with
     sum/mean/std/min/max/count for every metric, plus duration-weighted
     mean for rate/fraction metrics. Because this script aggregates over
     raw per-invocation data (not over already-aggregated rows), an
     'elementwise_mul' row's sum/mean/std is computed over all invocations
     of every kernel that was categorized as mul -- mathematically correct.
  5. Prunes the output to exactly the columns needed for the paper figures
     in Sections 4 and 5:

       Roofline file (8 columns):
         short_name        -- kernel group label
         invocations       -- number of kernel launches in this group
         pct_of_total_time -- share of total forward-pass wall time [%]
         total_duration_s  -- total wall time for this group [s]
         total_flops       -- tensor + ffma + hfma + dfma FLOPs [FLOP]
         dram_bytes        -- HBM read + write bytes [byte]
         arithmetic_intensity -- total_flops / dram_bytes [FLOP/byte]
         achieved_tflops   -- total_flops / total_duration_s / 1e12 [TFLOPS]

         Per-model roofline dot: plotter sums total_flops, dram_bytes,
         total_duration_s across all rows to get one (AI, TFLOPS) point.
         Per-kernel roofline dots: each row is one dot, colored by kernel
         type (tensor-core vs CUDA-core) and evaluated against the
         appropriate ceiling.

       Memory file (14 columns): unchanged -- see MEMORY_KEEP_COLS.
  6. Writes a kernel lookup CSV alongside each output mapping short_name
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
# Column groups
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Roofline column configuration
#
# The roofline plot (Figure 4.1) needs two quantities per kernel group:
#   Y-axis: achieved TFLOPS  = total_flops / total_duration_s / 1e12
#   X-axis: arithmetic intensity = total_flops / total_dram_bytes
#
# Both are computed in the downstream plotting script from the raw summed
# hardware counters stored here.  We intentionally do NOT pre-compute these
# derived quantities in this script so the plotter has full flexibility.
#
# Why NOT use SOL::Compute (SM) Throughput [%] for the Y-axis:
#   That metric is the MAX across all SM sub-pipeline utilizations (tensor,
#   FMA, LSU, etc.).  For kernels that mix tensor and scalar ops (e.g.
#   elementwise_silu), it reports the busiest sub-pipeline utilization, not
#   the actual FLOP throughput.  This overestimates achieved FLOPs for
#   non-GEMM kernels and makes the roofline operating point misleading.
#
# Correct FLOPs sources:
#   Tensor core FLOPs — two counters are needed because Flash Attention 2
#   and xformers attention kernels use the older Ampere HMMA instruction
#   path, while cuBLASLt GEMM kernels on H100 use the newer Hopper
#   HGMMA/WGMMA path. Each path increments a different hardware counter;
#   neither alone captures all tensor core FLOPs:
#     sm__ops_path_tensor_src_bf16_dst_fp32.sum
#       -- HGMMA/WGMMA path: used by nvjet_tst_* GEMM tiles on H100.
#     sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.sum
#       -- HMMA path: used by Flash Attention 2 (pytorch_flash::flash_fwd_*)
#          and xformers attention (fmha_cutlassF_*) kernels.
#   total_tensor_flops = hgmma + hmma  (both counted in same FLOPs units)
#   Non-tensor FLOPs (CUDA core FMA instructions, each = 2 FLOPs):
#     derived__sm__sass_thread_inst_executed_op_ffma_pred_on_x2 [inst]
#       -- FP32 FMA instructions × 2.
#     derived__sm__sass_thread_inst_executed_op_hfma_pred_on_x4 [inst]
#       -- FP16 FMA instructions × 4 (each FP16 FMA operates on 2 values
#          per lane, and the ×4 factor makes this comparable in FLOPs units
#          to the ×2 FFMA counter).
#     derived__sm__sass_thread_inst_executed_op_dfma_pred_on_x2 [inst]
#       -- FP64 FMA instructions × 2.
#   total_flops = tensor + ffma + hfma + dfma  (computed at plot time)
#
# Correct DRAM bytes:
#   dram__bytes_read.sum [byte]  +  dram__bytes_write.sum [byte]
#     -- actual HBM read and write traffic measured by the memory controller.
#        Using the controller-side measurement (dram__bytes) rather than the
#        L2-side measurement avoids double-counting cache effects.
#   total_dram_bytes = read + write  (computed at plot time)
#
# Duration for the time-breakdown bar chart (Figure 4.2):
#   SOL::Duration [s] | sum
# ---------------------------------------------------------------------------

# Prefix-matched columns fed into the aggregation pipeline.
# Only SOL::Duration is needed from the SOL section; the throughput-percentage
# columns are omitted because the downstream plotter uses the raw counters.
ROOFLINE_COLUMNS = [
    "SOL::Duration",
]

# Exact-name columns (NSight dot-notation) that are also pulled in for the
# roofline output.  These are matched by exact string and aggregated with
# sum only (they are raw hardware event counters; summing across invocations
# gives the total count for the kernel group, which is what the plotter needs).
ROOFLINE_EXACT_COLUMNS = [
    # Tensor core FLOPs: HGMMA path (H100 GEMM tiles via cuBLASLt nvjet_tst_*)
    "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    # Tensor core FLOPs: HMMA path (Flash Attention 2 and xformers attention)
    "sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.sum",
    # Non-tensor CUDA core FMA FLOPs (already scaled ×2 or ×4 in derived__ form)
    "derived__sm__sass_thread_inst_executed_op_ffma_pred_on_x2 [inst]",
    "derived__sm__sass_thread_inst_executed_op_hfma_pred_on_x4 [inst]",
    "derived__sm__sass_thread_inst_executed_op_dfma_pred_on_x2 [inst]",
    # DRAM traffic from the memory controller
    "dram__bytes_read.sum [byte]",
    "dram__bytes_write.sum [byte]",
]

# Columns kept in the memory output.  SOL columns are duplicated from the
# roofline set so each output file is self-contained.
MEMORY_COLUMNS = [
    # -- SOL context (duplicated) --
    "SOL::Duration",
    "SOL::Memory Throughput",
    "SOL::DRAM Throughput",
    "SOL::L1/TEX Cache Throughput",
    "SOL::L2 Cache Throughput",
    # -- MemWorkload --
    "MemWorkload::Memory Throughput",   # absolute byte/s -- needed for AI
    "MemWorkload::Mem Busy",
    "MemWorkload::Max Bandwidth",
    "MemWorkload::Mem Pipes Busy",
    "MemWorkload::L1/TEX Hit Rate",
    "MemWorkload::L2 Hit Rate",
    # NOTE: L2 Compression columns are intentionally omitted.  They are only
    # relevant when H100 lossless compression fires, which does not apply to
    # the BF16 attention/GEMM workloads profiled here, and they clutter the
    # output without contributing to any target figure.
]

# ---------------------------------------------------------------------------
# Final column selection after aggregation
#
# Each entry is the exact column name as it appears in the aggregated output:
#   "<metric full name> | <stat>"
# The four identity columns (short_name, invocations, total_duration,
# pct_of_total_time) are always kept and are not listed here.
# ---------------------------------------------------------------------------

# Memory output: 4 identity + 10 metric|stat = 14 columns total.
MEMORY_KEEP_COLS = [
    "MemWorkload::L1/TEX Hit Rate [%] | weighted_mean",
    "MemWorkload::L2 Hit Rate [%] | weighted_mean",
    "MemWorkload::Mem Busy [%] | weighted_mean",
    "MemWorkload::Mem Pipes Busy [%] | weighted_mean",
    "MemWorkload::Memory Throughput [byte/s] | weighted_mean",
    "SOL::DRAM Throughput [%] | weighted_mean",
    "SOL::Duration [s] | sum",
    "SOL::L1/TEX Cache Throughput [%] | weighted_mean",
    "SOL::L2 Cache Throughput [%] | weighted_mean",
    "SOL::Memory Throughput [%] | weighted_mean",
]

IDENTITY_COLS = ["short_name", "invocations",
                 "total_duration [s]", "pct_of_total_time [%]"]


def prune_columns(df: pd.DataFrame, keep_cols: list, label: str) -> pd.DataFrame:
    """
    Keep only IDENTITY_COLS + keep_cols from df.
    Warns if any requested column is missing (e.g. metric not collected
    for this profile run) so the caller knows the output will be narrower
    than expected.
    """
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        print(f"    WARNING [{label}]: requested columns not found and "
              f"will be absent from output: {missing}", file=sys.stderr)
    present = [c for c in keep_cols if c in df.columns]
    return df[IDENTITY_COLS + present]


# Stats to compute for every numeric metric.
STATS = ["sum", "mean", "std", "min", "max", "count"]

# Metrics whose unit indicates a rate or fraction -- these get an additional
# duration-weighted mean. Detected by unit substring in the column name.
RATE_UNIT_MARKERS = ["[%]", "[byte/s]", "[Hz]", "[cycle]"]

DURATION_COL_PREFIX = "SOL::Duration"        # resolved to full name at runtime


# ---------------------------------------------------------------------------
# Non-elementwise kernel grouping
#
# After elementwise categorisation the remaining kernels still contain many
# tile/variant rows that represent the same logical operation.  We collapse
# these into canonical group names *before* aggregation so the output has
# one row per logical unit.
#
# Rules are tested in order; the first match wins.  Each rule is a tuple:
#   (group_name, match_fn)
# where match_fn(short_name) -> bool.
# ---------------------------------------------------------------------------

def _make_grouping_rules():
    """Return ordered list of (group_name, predicate) pairs."""

    def startswith_any(name, prefixes):
        return any(name.startswith(p) for p in prefixes)

    rules = [
        # ---- Attention (Flash Attention forward, split-KV variants, fmha) --
        # These are all parts of the same logical "attention forward pass".
        # flash_fwd_splitkv_kernel + flash_fwd_splitkv_combine_kernel are
        # both launched per MHA call when the sequence is long enough to
        # trigger the split-KV path; keeping them together avoids a
        # misleading half-row for the combine step.
        (
            "attention_fwd",
            lambda n: startswith_any(n, [
                "pytorch_flash::flash_fwd_kernel",
                "pytorch_flash::flash_fwd_splitkv_kernel",
                "pytorch_flash::flash_fwd_splitkv_combine_kernel",
                "fmha_cutlassF_",       # older Flash Attention builds
                "fmha_v2",              # future-proofing
            ]),
        ),

        # ---- GEMM / linear layers (all tile variants + cuBLAS fallbacks) ---
        # nvjet_tst_* are the primary GEMM tiles dispatched by cuBLASLt on
        # H100 for BF16/FP16 GEMMs.  sm80_xmma_gemm_* and cutlass::Kernel2
        # are SIMT/FFMA fallbacks cuBLAS uses for shapes outside the tile
        # grid (e.g. very small N or FP32 GEMMs).  cublasLt::splitKreduce
        # is the split-K reduction kernel launched alongside large GEMMs.
        (
            "gemm_linear",
            lambda n: (
                n.startswith("nvjet_tst_")
                or n.startswith("sm80_xmma_gemm_")
                or n.startswith("cutlass::Kernel2")
                or n.startswith("cublasLt::splitKreduce_kernel")
            ),
        ),

        # ---- Tensor concatenation (KV-cache append, token concat) ----------
        (
            "memory_cat",
            lambda n: startswith_any(n, [
                "at::<unnamed>::CatArrayBatchedCopy",
                "native::<unnamed>::CatArrayBatchedCopy",
            ]),
        ),

        # ---- Top-k remasking (all kernels involved in the low-confidence
        #      remasking step unique to diffusion LM inference) -------------
        # This covers three kernel families that implement the same logical
        # operation across different PyTorch/CUDA versions:
        #   - DeviceRadixSort* / radixSortKVInPlace: radix sort for top-k
        #   - bitonicSortKVInPlace: bitonic sort fallback for small k
        #   - sbtopk::gatherTopK: top-k gather after sort
        #   - _scatter_gather_elementwise_kernel: scatter of remasked indices
        #   - index_elementwise_kernel: index-based masking bookkeeping
        #   - fill_reverse_indices_kernel: reverse index construction
        # Keeping them as one group shows the full remasking overhead as a
        # single bar in Figure 4.2, which is the right unit of comparison
        # against attention and GEMM. The kernel lookup file preserves the
        # per-kernel breakdown for anyone who wants to dig deeper.
        (
            "topk_sampling",
            lambda n: any(pat in n for pat in [
                "DeviceRadixSort",
                "radixSortKVInPlace",
                "bitonicSortKVInPlace",
                "sbtopk::gatherTopK",
                "_scatter_gather_elementwise_kernel",
                "index_elementwise_kernel",
                "fill_reverse_indices_kernel",
            ]),
        ),
    ]
    return rules


_GROUPING_RULES = _make_grouping_rules()


def apply_group(short_name: str) -> str:
    """
    If short_name matches a grouping rule, return the group name.
    Otherwise return short_name unchanged.
    """
    for group_name, predicate in _GROUPING_RULES:
        if predicate(short_name):
            return group_name
    return short_name


# ---------------------------------------------------------------------------
# Kernel name shortening / categorization (elementwise)
# ---------------------------------------------------------------------------

ELEMENTWISE_PREFIXES = (
    "void at::elementwise_kernel",
    "void at::vectorized_elementwise_kernel",
    "void at::unrolled_elementwise_kernel",
    # Newer PyTorch builds (and LLaDA 2.1 mini) register the same kernels
    # under the 'native::' namespace instead of 'at::'.  The template
    # structure and functor names are identical; only the prefix differs.
    "void native::elementwise_kernel",
    "void native::vectorized_elementwise_kernel",
    "void native::unrolled_elementwise_kernel",
)


def _extract_elementwise_op(kernel_name: str) -> str:
    """
    Return a short op tag for an elementwise kernel, e.g. 'mul', 'add', 'copy',
    'silu', 'rsqrt', etc.  Falls back to 'other' if no pattern matches.
    Works for both at:: and native:: namespace variants.
    """
    NS = r"(?:at|native)"

    # --- binary ops via BinaryFunctor<..., binary_internal::<Op>Functor<...>>
    m = re.search(r"binary_internal::(\w+)Functor", kernel_name)
    if m:
        return m.group(1).lower()

    # --- CUDAFunctor_<op>, CUDAFunctorOnSelf_<op>, CUDAFunctorOnOther_<op>
    m = re.search(r"CUDAFunctor(?:OnSelf|OnOther)?_(\w+?)[<,>]", kernel_name)
    if m:
        return m.group(1).lower()

    # --- Named <op>_kernel_cuda functions (at:: and native::)
    m = re.search(rf"{NS}::(?:<unnamed>::)?(\w+)_kernel_cuda", kernel_name)
    if m:
        op = m.group(1)
        if op.endswith("_copy"):
            return "copy"
        return op.lower()

    # --- Named <op>_tensor_*_kernel_impl (at:: and native::)
    m = re.search(rf"{NS}::(?:<unnamed>::)?(\w+?)_tensor_\w+_kernel_impl",
                  kernel_name)
    if m:
        return m.group(1).lower()
    m = re.search(rf"{NS}::(?:<unnamed>::)?(\w+?)_kernel_impl", kernel_name)
    if m:
        return m.group(1).lower()

    # --- Named <op>_kernel (skip wrapper names; at:: and native::)
    for m in re.finditer(
            rf"{NS}::(?:<unnamed>::)?(\w+)_kernel(?![_a-zA-Z])", kernel_name):
        op = m.group(1)
        if op not in {
            "vectorized_elementwise", "elementwise", "unrolled_elementwise",
            "reduce", "gpu",
        }:
            return op.lower()

    return "other"


def shorten_kernel_name(kernel_name: str) -> str:
    """
    Return a short, human-readable label for a kernel name.

    Elementwise kernels -> 'elementwise_<op>' (e.g. 'elementwise_silu').
    Other kernels -> leading identifier (up to first '<' or '(').
    """
    if kernel_name.startswith(ELEMENTWISE_PREFIXES):
        return f"elementwise_{_extract_elementwise_op(kernel_name)}"

    name = kernel_name
    if name.startswith("void "):
        name = name[5:]

    name = name.replace("<unnamed>", "§UNNAMED§")
    m = re.match(r"[^<(]+", name)
    short = m.group(0).strip() if m else name
    short = short.replace("§UNNAMED§", "<unnamed>")
    short = short.rstrip(":")
    return short


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
    """Return list of df columns matching any prefix, and missing prefixes."""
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
    Returns a DataFrame with one row per short_name.
    """
    grouped = df.groupby("short_name", sort=False)[metric_cols].agg(STATS)
    grouped.columns = [f"{metric} | {stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()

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

    dur_sum = f"{duration_col} | sum"
    dur_count = f"{duration_col} | count"
    grouped.insert(1, "invocations", grouped[dur_count].astype(int))
    grouped.insert(2, "total_duration [s]", grouped[dur_sum])
    total = grouped[dur_sum].sum()
    grouped.insert(3, "pct_of_total_time [%]",
                   100.0 * grouped[dur_sum] / total if total > 0 else 0.0)

    grouped = grouped.sort_values("total_duration [s]",
                                  ascending=False).reset_index(drop=True)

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
    raw_ncu_markers = {"Section Name", "Metric Name", "Metric Unit",
                       "Metric Value"}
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
    dur_matches = [c for c in df.columns
                   if c.startswith(DURATION_COL_PREFIX + " [")]
    if not dur_matches:
        print(f"ERROR: could not find a '{DURATION_COL_PREFIX}' column.",
              file=sys.stderr)
        sys.exit(2)
    duration_col = dur_matches[0]

    # ---- Step 1: shorten / categorize elementwise kernel names -----------
    print(f"[2/5] Categorizing and grouping kernel names ...", file=sys.stderr)
    df["short_name"] = df["Kernel Name"].map(shorten_kernel_name)

    # ---- Step 2: collapse non-elementwise tile/variant kernels -----------
    # apply_group maps e.g. "nvjet_tst_64x8_64x16_2x4_v_bz_TNT" -> "gemm_linear"
    # and "pytorch_flash::flash_fwd_kernel<...>" -> "attention_fwd".
    # Elementwise_* names pass through unchanged (none of the group rules
    # match them because they start with "elementwise_").
    df["short_name"] = df["short_name"].map(apply_group)

    n_unique_full = df["Kernel Name"].nunique()
    n_unique_short = df["short_name"].nunique()
    print(
        f"    {n_unique_full} unique full names -> {n_unique_short} "
        f"logical kernels after elementwise categorisation and grouping",
        file=sys.stderr,
    )

    # Print the final logical kernel list so the user can audit it.
    dur_by_group = (
        df.groupby("short_name")[duration_col]
        .sum()
        .sort_values(ascending=False)
    )
    total_dur = dur_by_group.sum()
    print("    Logical kernels (sorted by total duration):", file=sys.stderr)
    for name, dur in dur_by_group.items():
        pct = 100.0 * dur / total_dur if total_dur > 0 else 0.0
        print(f"      {name:<45s}  {pct:5.1f}%", file=sys.stderr)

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
        stem = stem[: -len("_summary")]

    # ---- Roofline output --------------------------------------------------
    print(f"[3/5] Aggregating roofline view ...", file=sys.stderr)
    rf_df = df[["Kernel Name", "short_name"] + rf_cols].copy()
    for c in rf_cols:
        rf_df[c] = pd.to_numeric(rf_df[c], errors="coerce")
    rf_agg = aggregate_by_short_name(rf_df, rf_cols, duration_col)

    # Collect exact-named hardware counter columns by summing per kernel group.
    # These use NSight dot-notation and are not matched by select_columns().
    exact_sums = {}
    for exact_col in ROOFLINE_EXACT_COLUMNS:
        if exact_col in df.columns:
            exact_sums[exact_col] = (
                pd.to_numeric(df[exact_col], errors="coerce")
                .groupby(df["short_name"])
                .sum()
            )
        else:
            print(
                f"    WARNING: exact roofline col not found: {exact_col}",
                file=sys.stderr,
            )
            exact_sums[exact_col] = pd.Series(
                0.0, index=rf_agg["short_name"]
            ).set_axis(rf_agg["short_name"])

    def _get(col):
        """Return per-group Series for an exact column, aligned to rf_agg."""
        s = exact_sums.get(col, pd.Series(dtype=float))
        return rf_agg["short_name"].map(s).fillna(0.0)

    # Pre-compute all derived roofline quantities so the plotter receives
    # ready-to-use numbers and needs no knowledge of raw counter names.
    #
    # total_flops: sum of tensor-core ops (BF16, each = 2 FLOPs) and CUDA-core
    #   FMA instructions already scaled by ×2/×4 in the derived__ metrics.
    # dram_bytes:  total HBM traffic (reads + writes) from the memory controller.
    # arithmetic_intensity: FLOP/byte -- X-axis of the roofline plot.
    # achieved_tflops: Y-axis of the roofline plot.
    #   For per-kernel dots: each row is one dot.
    #   For per-model dot:   plotter sums total_flops, dram_bytes, and
    #                        total_duration_s across all rows first.
    dur_sum_col  = f"{duration_col} | sum"
    # Tensor core: HGMMA path (cuBLASLt nvjet_tst_* GEMMs on H100) +
    #              HMMA path  (Flash Attention 2 and xformers kernels).
    hgmma_flops  = _get("sm__ops_path_tensor_src_bf16_dst_fp32.sum")
    hmma_flops   = _get("sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32_sparsity_off.sum")
    tensor_flops = hgmma_flops + hmma_flops
    # Non-tensor CUDA core FMA FLOPs (already scaled ×2 or ×4).
    ffma_flops   = _get("derived__sm__sass_thread_inst_executed_op_ffma_pred_on_x2 [inst]")
    hfma_flops   = _get("derived__sm__sass_thread_inst_executed_op_hfma_pred_on_x4 [inst]")
    dfma_flops   = _get("derived__sm__sass_thread_inst_executed_op_dfma_pred_on_x2 [inst]")
    dram_read    = _get("dram__bytes_read.sum [byte]")
    dram_write   = _get("dram__bytes_write.sum [byte]")

    cuda_flops   = ffma_flops + hfma_flops + dfma_flops
    total_flops  = tensor_flops + cuda_flops
    dram_bytes   = dram_read + dram_write
    duration_s   = rf_agg[dur_sum_col]

    # kernel_type: "tensor_core" if >50% of FLOPs are tensor core instructions,
    # else "cuda_core". Pure memory kernels (zero total FLOPs) default to
    # "cuda_core". Used by the plotter to assign dots to the correct ceiling
    # in the per-kernel two-ceiling roofline figure.
    tc_fraction  = (tensor_flops / total_flops.replace(0.0, float("nan"))).fillna(0.0)
    kernel_type  = tc_fraction.map(lambda x: "tensor_core" if x > 0.5 else "cuda_core")

    rf_out_df = pd.DataFrame({
        "short_name":           rf_agg["short_name"],
        "invocations":          rf_agg["invocations"],
        "pct_of_total_time":    rf_agg["pct_of_total_time [%]"],
        "total_duration_s":     duration_s,
        "total_flops":          total_flops,
        "dram_bytes":           dram_bytes,
        "arithmetic_intensity": (total_flops / dram_bytes).where(dram_bytes > 0),
        "achieved_tflops":      (total_flops / duration_s / 1e12).where(duration_s > 0),
        "kernel_type":          kernel_type,
    })

    rf_lookup = build_kernel_lookup(rf_df)

    roofline_dir.mkdir(parents=True, exist_ok=True)
    rf_out = roofline_dir / f"{stem}_roofline.csv"
    rf_lookup_out = roofline_dir / f"{stem}_roofline_kernels.csv"
    rf_out_df.to_csv(rf_out, index=False)
    rf_lookup.to_csv(rf_lookup_out, index=False)
    print(
        f"    -> {rf_out}  ({len(rf_out_df)} rows, {len(rf_out_df.columns)} cols)",
        file=sys.stderr,
    )
    print(
        f"    -> {rf_lookup_out}  ({len(rf_lookup)} kernel categories)",
        file=sys.stderr,
    )

    # ---- Memory output ----------------------------------------------------
    print(f"[4/5] Aggregating memory view ...", file=sys.stderr)
    mem_df = df[["Kernel Name", "short_name"] + mem_cols].copy()
    for c in mem_cols:
        mem_df[c] = pd.to_numeric(mem_df[c], errors="coerce")
    mem_agg = aggregate_by_short_name(mem_df, mem_cols, duration_col)
    mem_agg = prune_columns(mem_agg, MEMORY_KEEP_COLS, "memory")
    mem_lookup = build_kernel_lookup(mem_df)

    memory_dir.mkdir(parents=True, exist_ok=True)
    mem_out = memory_dir / f"{stem}_memory.csv"
    mem_lookup_out = memory_dir / f"{stem}_memory_kernels.csv"
    mem_agg.to_csv(mem_out, index=False)
    mem_lookup.to_csv(mem_lookup_out, index=False)
    print(
        f"    -> {mem_out}  ({len(mem_agg)} rows, {len(mem_agg.columns)} cols)",
        file=sys.stderr,
    )
    print(
        f"    -> {mem_lookup_out}  ({len(mem_lookup)} kernel categories)",
        file=sys.stderr,
    )

    print(f"[5/5] Done.", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Per-invocation summary CSV(s) from summarize_ncu.py",
    )
    ap.add_argument(
        "--roofline-dir",
        type=Path,
        default=Path("./roofline"),
        help="Output directory for roofline files (default: ./roofline)",
    )
    ap.add_argument(
        "--memory-dir",
        type=Path,
        default=Path("./memory"),
        help="Output directory for memory files (default: ./memory)",
    )
    args = ap.parse_args()

    for p in args.inputs:
        if not p.exists():
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            sys.exit(1)
        process(p, args.roofline_dir, args.memory_dir)


if __name__ == "__main__":
    main()