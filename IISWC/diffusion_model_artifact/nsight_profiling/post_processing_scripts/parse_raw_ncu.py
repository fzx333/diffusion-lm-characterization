"""
Parse an NSight Compute "raw" CSV export (produced by `ncu --page raw --csv`)
into a per-kernel-invocation wide CSV in the same format as summarize_ncu.py.

How the raw export differs from the sections export:
  - Wide format: one row per kernel invocation, one column per metric.
  - Row 1 is column names, row 2 is units (mostly empty), data starts at row 3.
  - 800+ metric columns covering DRAM, caches, tensor cores, FMA units,
    occupancy, launch config, and a mountain of per-tensor-core MMA counters
    broken out by precision and sparsity.
  - No Section Name / Metric Name / Rule Name columns -- just flat metric cols.

Design decisions:
  1. Drop run-level constants (Process ID, Host, Context, Device, CC) to a
     metadata sidecar. Same pattern as summarize_ncu.py.
  2. Drop the entire "device__attribute_*" family -- these are GPU hardware
     facts (# SMs, L2 size, max threads per block, etc.) that never change
     across kernels. They belong in metadata, not per-row.
  3. Drop nvlink__/pcie__/numa__/c2clink__/profiler__ columns entirely.
     Not relevant for this analysis and mostly zero in single-GPU inference.
  4. Drop the duplicate launch-config columns (Block Size, Grid Size as
     tuple strings) -- the numeric launch__grid_size / launch__block_size
     metrics carry the same info in a more usable form.
  5. Keep every column the user might want for roofline/memory analysis:
     time, DRAM bytes and throughput, cache throughputs and hit rates,
     SOL percentages, ALL tensor-op FLOP counters, non-tensor FMA
     instructions, occupancy, launch config, frequency.
  6. Normalize numeric values to SI base units, using the per-column unit
     from row 2 (not per-value like the sections file).

Outputs:
  <stem>_raw_summary.csv   -- per-invocation wide CSV
  <stem>_raw_metadata.txt  -- run-level constants + device attributes + column legend
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Column filtering
# ---------------------------------------------------------------------------

# Columns to always keep regardless of family.
IDENTITY_COLS = {"ID", "Kernel Name"}

# Columns that are constant across the whole run -- move to metadata.
RUN_CONSTANT_COLS = {
    "Process ID", "Process Name", "Host Name",
    "Context", "Stream", "Device", "CC",
}

# Columns that are redundant with numeric metric columns -- drop entirely.
REDUNDANT_COLS = {"Block Size", "Grid Size"}  # tuples; launch__*_size covers it

# Column name prefixes to drop entirely (family-level filtering).
DROP_PREFIXES = (
    "device__attribute_",   # hardware facts -- constant per GPU
    "nvlink__",             # multi-GPU interconnect -- not our case
    "pcie__",               # PCIe bandwidth -- not our use case
    "numa__",               # NUMA topology -- not our use case
    "c2clink__",            # chip-to-chip links -- not our use case
    "profiler__",           # NSight profiler internals
    "launch__func_cache_config",     # single value, covered by launch__shared_mem_config_size
    "launch__function_pcs",           # pointer values, not useful
    "launch__context_id",             # same as run-level Context
    "launch__device_id",              # same as run-level Device
    "launch__stream_id",              # same as run-level Stream
    "launch__sm_count",               # device attribute, not per-launch
    "launch__tpc_count",              # device attribute
    "launch__tpc_enabled",            # device attribute
    "launch__uses_cdp",               # not used here
    "launch__uses_green_context",     # not used here
    "launch__uses_vgpu",              # not used here
    "launch__cluster_",               # cluster launch stats -- keep only if needed
    "launch__cluster",                # safety net for above
    "derived_tempMetric",             # internal
)


# ---------------------------------------------------------------------------
# Unit normalization -- shared table with summarize_ncu.py (duplicated here
# rather than imported, to keep each script runnable standalone).
# ---------------------------------------------------------------------------

UNIT_SCALE = {
    # time -> seconds
    "s":   1.0,
    "ms":  1e-3,
    "us":  1e-6,
    "ns":  1e-9,
    # frequency -> Hz
    "Hz":  1.0,
    "Khz": 1e3, "KHz": 1e3,
    "Mhz": 1e6, "MHz": 1e6,
    "Ghz": 1e9, "GHz": 1e9,
    # data rate -> byte/s
    "byte/s":  1.0,
    "Kbyte/s": 1e3,
    "Mbyte/s": 1e6,
    "Gbyte/s": 1e9,
    "Tbyte/s": 1e12,
    # memory size -> byte
    "byte":         1.0,
    "Kbyte":        1e3,
    "Mbyte":        1e6,
    "Gbyte":        1e9,
    "Tbyte":        1e12,
    "byte/block":   1.0,
    "Kbyte/block":  1e3,
    "Mbyte/block":  1e6,
    # bytes-per-cycle -- keep as byte/cycle, no rescale
    "byte/cycle":   1.0,
    "Kbyte/cycle":  1e3,
    "Mbyte/cycle":  1e6,
    "Gbyte/cycle":  1e9,
}

# Units that are dimensionless / categorical / already canonical -- passthrough.
PASSTHROUGH_UNITS = {
    "%", "cycle", "register/thread", "thread", "SM", "warp",
    "block", "cluster", "SM/block", "inst", "pass", "sector",
    "sector/s", "sector/us", "sector/ns", "1/cycle", "1/ns", "1/s",
    "inst/cycle", "ratio",
}

CANONICAL_UNIT_FOR = {
    "s": "s", "ms": "s", "us": "s", "ns": "s",
    "Hz": "Hz", "Khz": "Hz", "KHz": "Hz", "Mhz": "Hz", "MHz": "Hz",
    "Ghz": "Hz", "GHz": "Hz",
    "byte/s": "byte/s", "Kbyte/s": "byte/s", "Mbyte/s": "byte/s",
    "Gbyte/s": "byte/s", "Tbyte/s": "byte/s",
    "byte": "byte", "Kbyte": "byte", "Mbyte": "byte", "Gbyte": "byte",
    "Tbyte": "byte",
    "byte/block": "byte/block", "Kbyte/block": "byte/block",
    "Mbyte/block": "byte/block",
    "byte/cycle": "byte/cycle", "Kbyte/cycle": "byte/cycle",
    "Mbyte/cycle": "byte/cycle", "Gbyte/cycle": "byte/cycle",
}


def parse_numeric(value):
    if pd.isna(value):
        return None
    s = str(value).strip()
    if s == "" or s.lower() == "nan":
        return None
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def normalize_column(values: pd.Series, unit: str):
    """
    Normalize a whole column at once (all values share the same unit).
    Returns (normalized_series, canonical_unit_string).
    """
    unit = (unit or "").strip()

    # Categorical / unknown: try numeric, fall back to raw string.
    if unit == "" or unit not in UNIT_SCALE and unit not in PASSTHROUGH_UNITS:
        # Try to coerce numeric (strip commas, etc.), leaving non-numeric as-is.
        out = values.map(parse_numeric)
        # If everything parsed to None AND the original had non-empty strings,
        # return the original (it's a categorical column like "PolicySpread").
        if out.isna().all() and values.astype(str).str.strip().ne("").any():
            return values, unit
        return out, unit

    if unit in PASSTHROUGH_UNITS:
        return values.map(parse_numeric), unit

    # Scaled unit: rescale to SI base.
    scale = UNIT_SCALE[unit]
    return values.map(parse_numeric) * scale, CANONICAL_UNIT_FOR[unit]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def should_drop_column(col: str) -> bool:
    if col in IDENTITY_COLS or col in RUN_CONSTANT_COLS:
        return False  # these are handled separately below
    if col in REDUNDANT_COLS:
        return True
    return any(col.startswith(p) for p in DROP_PREFIXES)


def parse_raw(csv_path: Path, out_dir: Path):
    print(f"[1/5] Reading {csv_path.name} ...", file=sys.stderr)
    # Read header and units row, then data.
    # The raw export has a 2-line header: row 1 = column names, row 2 = units.
    with open(csv_path) as f:
        # Use csv module logic via pandas to handle quoting.
        pass
    # Read row 2 as the units line, then row 1 as the header for the rest.
    df = pd.read_csv(csv_path, dtype=str, low_memory=False, keep_default_na=False)
    if len(df) < 1:
        print("ERROR: file has no data rows.", file=sys.stderr)
        sys.exit(2)
    # First row of df is the units row; remaining rows are actual data.
    units_row = df.iloc[0]
    df = df.iloc[1:].reset_index(drop=True)

    original_cols = len(df.columns)
    original_rows = len(df)

    # Guard against someone passing a sections-export CSV here.
    if "Section Name" in df.columns and "Metric Name" in df.columns:
        print(
            "ERROR: this looks like a sections-export CSV (has 'Section Name' /\n"
            "'Metric Name' columns). Use summarize_ncu.py for that format instead.",
            file=sys.stderr,
        )
        sys.exit(2)

    # --- Extract run-level constants --------------------------------------
    print(f"[2/5] Extracting run-level constants ...", file=sys.stderr)
    metadata = {}
    for col in RUN_CONSTANT_COLS:
        if col in df.columns:
            uniq = df[col].dropna().unique()
            if len(uniq) == 1:
                metadata[col] = uniq[0]
            df = df.drop(columns=[col])

    # Extract device attributes into metadata (all constant per GPU).
    device_attrs = {}
    for col in list(df.columns):
        if col.startswith("device__attribute_"):
            uniq = df[col].dropna().unique()
            if len(uniq) == 1:
                device_attrs[col[len("device__attribute_"):]] = uniq[0]
            # Even if not unique (shouldn't happen on a single GPU), we drop it.
            df = df.drop(columns=[col])

    # --- Drop unwanted column families ------------------------------------
    print(f"[3/5] Filtering columns ...", file=sys.stderr)
    kept_cols = []
    dropped_cols = []
    for col in df.columns:
        if should_drop_column(col):
            dropped_cols.append(col)
        else:
            kept_cols.append(col)
    df = df[kept_cols].copy()

    # --- Normalize units per column ---------------------------------------
    print(f"[4/5] Normalizing units ...", file=sys.stderr)
    new_colnames = {}
    for col in df.columns:
        if col in IDENTITY_COLS:
            continue
        unit = units_row.get(col, "")
        normalized_values, canonical_unit = normalize_column(df[col], unit)
        df[col] = normalized_values
        # Rename column to embed the unit. But suppress the suffix when the
        # column name itself already describes the unit -- e.g. a column
        # ending in ".per_second" with unit "1/s" doesn't need "[1/s]"
        # appended; the name already says it.
        suppress = False
        if canonical_unit in ("", "1/s", "1/ns", "1/cycle", "ratio"):
            suppress = True
        if col.endswith(".per_second") or col.endswith(".per_cycle_elapsed") \
           or col.endswith(".per_cycle_active"):
            suppress = True
        if canonical_unit and not suppress:
            new_colnames[col] = f"{col} [{canonical_unit}]"
    df = df.rename(columns=new_colnames)

    # Coerce numeric dtypes where possible.
    for col in df.columns:
        if col in IDENTITY_COLS:
            continue
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass

    # Sort by ID for stability.
    df["ID"] = pd.to_numeric(df["ID"], errors="coerce")
    df = df.sort_values("ID").reset_index(drop=True)

    # --- Write outputs ----------------------------------------------------
    print(f"[5/5] Writing outputs ...", file=sys.stderr, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = csv_path.stem
    if stem.endswith("_raw"):
        stem = stem[:-4]  # don't duplicate _raw

    summary_path  = out_dir / f"{stem}_raw_summary.csv"
    metadata_path = out_dir / f"{stem}_raw_metadata.txt"

    df.to_csv(summary_path, index=False)

    with open(metadata_path, "w") as f:
        f.write(f"# NSight Compute RAW-export summary\n")
        f.write(f"# Source file: {csv_path.name}\n")
        f.write(f"# Original columns: {original_cols}\n")
        f.write(f"# Dropped columns:  {len(dropped_cols)}\n")
        f.write(f"# Kept metric columns: {len(df.columns) - len(IDENTITY_COLS)}\n")
        f.write(f"# Kernel invocations: {original_rows}\n")
        f.write(f"\n## Run-level constants\n")
        for k, v in metadata.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\n## Device attributes (from device__attribute_*)\n")
        for k, v in device_attrs.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\n## Column families dropped\n")
        f.write(f"device__attribute_*   hardware facts, constant per GPU\n")
        f.write(f"nvlink__*, pcie__*    multi-GPU / PCIe links -- N/A single-GPU\n")
        f.write(f"numa__*, c2clink__*   system topology -- N/A\n")
        f.write(f"profiler__*           NSight internals\n")
        f.write(f"(redundant)           Block Size, Grid Size tuples (see launch__*)\n")
        f.write(f"\n## Unit normalization\n")
        f.write(f"Numeric metric values rescaled to SI base: s, Hz, byte, byte/s.\n")
        f.write(f"Unit is embedded in each column header as 'NAME [unit]'.\n")
        f.write(f"\n## Kept columns ({len(df.columns)})\n")
        for c in df.columns:
            f.write(f"  {c}\n")

    print(f"  -> {summary_path}", file=sys.stderr, flush=True)
    print(f"  -> {metadata_path}", file=sys.stderr, flush=True)
    print(f"  columns: {original_cols} -> {len(df.columns)}", file=sys.stderr)
    return summary_path, metadata_path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="Raw-export CSV file(s)")
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("."),
                    help="Output directory (default: current dir)")
    args = ap.parse_args()

    for p in args.inputs:
        if not p.exists():
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            sys.exit(1)
        parse_raw(p, args.out_dir)


if __name__ == "__main__":
    main()