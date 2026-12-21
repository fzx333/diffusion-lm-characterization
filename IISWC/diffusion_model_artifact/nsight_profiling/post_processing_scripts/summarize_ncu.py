"""
Summarize an NSight Compute CSV export (long format, one row per metric)
into a per-kernel-invocation wide CSV.

Design decisions (documented inline where they happen):
  1. Drop run-level constants (ProcessID, Host, Context, Device, CC, Stream):
     written once to a sidecar metadata header comment, not repeated on every row.
  2. Drop NVIDIA advisor rules (SOLBottleneck, LaunchConfiguration, etc.):
     they are prescriptive commentary, not profiling data. The underlying
     metrics they derive from are preserved.
  3. Drop chart-only sections (SpeedOfLight, SpeedOfLight_RooflineChart,
     MemoryWorkloadAnalysis_Chart, LaunchStats) -- they carry zero metrics,
     only rule text.
  4. Drop the Block Size / Grid Size *columns* -- redundant with the metrics
     of the same name in Launch Statistics.
  5. Normalize numeric values to SI base units (seconds, bytes/sec, Hz, bytes).
     NSight auto-scales per kernel (Duration=us for fast kernels, ms for slow;
     Memory Throughput in G/M/Tbyte/s depending on magnitude), so a naive pivot
     silently mixes units. We normalize and record the canonical unit.
  6. Disambiguate metrics that appear in multiple sections with different
     meanings (e.g. "Memory Throughput" exists as % under SOL and as byte/s
     under Memory Workload Analysis) by prefixing the section.

Outputs:
  <stem>_summary.csv   -- one row per kernel invocation, columns = metrics
  <stem>_metadata.txt  -- run-level constants + column legend
"""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Sections that only carry advisor-rule text, no metrics. Drop entirely.
EMPTY_SECTIONS = {
    "SpeedOfLight",
    "SpeedOfLight_RooflineChart",
    "MemoryWorkloadAnalysis_Chart",
    "LaunchStats",
}

# Short tags per section, used to disambiguate same-named metrics.
SECTION_TAGS = {
    "GPU Speed Of Light Throughput": "SOL",
    "Memory Workload Analysis":      "MemWorkload",
    "Launch Statistics":              "Launch",
    "Occupancy":                      "Occupancy",
}

# Columns that are either run-level constants or redundant with metric rows.
# Promoted to metadata (if constant) or dropped (if redundant).
RUN_CONSTANT_CANDIDATES = [
    "Process ID", "Process Name", "Host Name",
    "Context", "Stream", "Device", "CC",
]
REDUNDANT_COLUMNS = ["Block Size", "Grid Size"]  # duplicated as metrics


# ---------------------------------------------------------------------------
# Unit normalization
# ---------------------------------------------------------------------------
# NSight Compute auto-scales units per kernel for readability. For machine
# analysis we want a single canonical unit per metric. Multipliers below
# convert the displayed unit to its SI base.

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
    "byte/block":   1.0,
    "Kbyte/block":  1e3,
    "Mbyte/block":  1e6,
}

# Dimensionless / categorical / already-canonical units: keep value, don't rescale.
PASSTHROUGH_UNITS = {
    "%", "cycle", "register/thread", "thread", "SM", "warp",
    "block", "cluster", "SM/block",
}

# Map the base SI unit chosen for each dimension, used as the column suffix.
CANONICAL_UNIT_FOR = {
    # time family
    "s": "s", "ms": "s", "us": "s", "ns": "s",
    # freq family
    "Hz": "Hz", "Khz": "Hz", "KHz": "Hz", "Mhz": "Hz", "MHz": "Hz", "Ghz": "Hz", "GHz": "Hz",
    # data-rate family
    "byte/s": "byte/s", "Kbyte/s": "byte/s", "Mbyte/s": "byte/s",
    "Gbyte/s": "byte/s", "Tbyte/s": "byte/s",
    # size family
    "byte": "byte", "Kbyte": "byte", "Mbyte": "byte", "Gbyte": "byte",
    "byte/block": "byte/block", "Kbyte/block": "byte/block", "Mbyte/block": "byte/block",
}


def parse_numeric(value):
    """Convert NSight's string values ('13,571', '1.04') to float, else None."""
    if pd.isna(value):
        return None
    s = str(value).strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def normalize_value(value, unit):
    """
    Return (canonical_value, canonical_unit).

    - If unit is None/NaN/empty: value kept as-is, unit stays empty.
    - If unit is in UNIT_SCALE: rescale to SI base (e.g. Ghz -> Hz).
    - If unit is in PASSTHROUGH_UNITS: keep unit as-is.
    - If the value isn't numeric (e.g. 'PolicySpread', 'all'): keep raw value,
      no rescale. Downstream code sees the raw string.
    """
    num = parse_numeric(value)

    # Non-numeric categorical values: preserve verbatim, no unit.
    if num is None:
        return value, unit if isinstance(unit, str) and unit else ""

    if not isinstance(unit, str) or unit == "" or pd.isna(unit):
        return num, ""

    if unit in UNIT_SCALE:
        return num * UNIT_SCALE[unit], CANONICAL_UNIT_FOR[unit]

    if unit in PASSTHROUGH_UNITS:
        return num, unit

    # Unknown unit: don't silently rescale; keep raw value + original unit.
    return num, unit


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def summarize(csv_path: Path, out_dir: Path):
    print(f"[1/5] Reading {csv_path.name} ...", file=sys.stderr)
    df = pd.read_csv(csv_path, dtype=str, low_memory=False)
    original_rows = len(df)

    # --- Drop advisor-rule rows ------------------------------------------------
    # Rule rows are identified by Rule Name being non-empty. They carry no
    # Metric Value, just prescriptive commentary. Per user request, drop them.
    before = len(df)
    df = df[df["Rule Name"].isna() | (df["Rule Name"] == "")].copy()
    print(f"[2/5] Dropped {before - len(df)} advisor-rule rows "
          f"(SOLBottleneck, LaunchConfiguration, etc.)", file=sys.stderr)

    # --- Drop empty chart-only sections ----------------------------------------
    df = df[~df["Section Name"].isin(EMPTY_SECTIONS)].copy()

    # --- Drop rows with no actual metric ---------------------------------------
    df = df[df["Metric Name"].notna() & (df["Metric Name"] != "")].copy()

    # --- Extract run-level constants -------------------------------------------
    # Any column that has exactly one unique value across the whole run is
    # a constant and belongs in metadata, not the per-kernel table.
    metadata = {}
    for col in RUN_CONSTANT_CANDIDATES:
        if col in df.columns:
            uniq = df[col].dropna().unique()
            if len(uniq) == 1:
                metadata[col] = uniq[0]
                df = df.drop(columns=[col])
            elif len(uniq) == 0:
                df = df.drop(columns=[col])
            # else: keep as regular column (varies -- shouldn't happen in practice)

    # --- Drop redundant columns ------------------------------------------------
    # Block Size / Grid Size appear as both launch-config columns (as tuples)
    # and as metric rows (as products). Keep the metric-row version, which
    # is numeric and matches downstream metric naming.
    for col in REDUNDANT_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # --- Normalize units -------------------------------------------------------
    print(f"[3/5] Normalizing units to SI base ...", file=sys.stderr)
    norm = df.apply(
        lambda r: normalize_value(r["Metric Value"], r["Metric Unit"]),
        axis=1, result_type="expand",
    )
    df["_value"] = norm[0]
    df["_unit"]  = norm[1]

    # --- Build disambiguated column names --------------------------------------
    # "Memory Throughput" exists in two sections with different units -- we must
    # prefix by section. For uniformity, prefix every metric.
    def make_col(section, metric, unit):
        tag = SECTION_TAGS.get(section, section.replace(" ", ""))
        unit_suffix = f" [{unit}]" if unit else ""
        return f"{tag}::{metric}{unit_suffix}"

    df["_col"] = [
        make_col(s, m, u)
        for s, m, u in zip(df["Section Name"], df["Metric Name"], df["_unit"])
    ]

    # --- Pivot wide ------------------------------------------------------------
    # Index = per-invocation identity (ID + Kernel Name + launch config).
    # Columns = disambiguated metrics.
    print(f"[4/5] Pivoting to wide format ...", file=sys.stderr)

    index_cols = ["ID", "Kernel Name"]
    # Guard against duplicate (index, column) pairs -- if NSight ever emits the
    # same metric twice in one section for one kernel, take the last value and
    # warn, rather than silently aggregating.
    dup_mask = df.duplicated(subset=index_cols + ["_col"], keep=False)
    if dup_mask.any():
        n_dup = dup_mask.sum()
        print(f"    WARNING: {n_dup} duplicate (ID, metric) pairs found; "
              f"keeping last occurrence.", file=sys.stderr)
        df = df.drop_duplicates(subset=index_cols + ["_col"], keep="last")

    wide = df.pivot(index=index_cols, columns="_col", values="_value").reset_index()
    wide.columns.name = None

    # Stable column order: ID, Kernel Name, then metrics grouped by section tag.
    meta_cols = ["ID", "Kernel Name"]
    metric_cols = sorted(
        [c for c in wide.columns if c not in meta_cols],
        key=lambda c: (c.split("::")[0], c),
    )
    wide = wide[meta_cols + metric_cols]

    # Numeric dtypes where possible (pivot leaves them object when mixed).
    # pd.to_numeric errors='ignore' was removed in pandas 2.2 -- do it manually.
    for c in metric_cols:
        try:
            wide[c] = pd.to_numeric(wide[c])
        except (ValueError, TypeError):
            pass  # leave as object (non-numeric metric like 'PolicySpread')

    # Sort by ID to preserve kernel execution order.
    wide["ID"] = pd.to_numeric(wide["ID"], errors="coerce")
    wide = wide.sort_values("ID").reset_index(drop=True)

    # --- Write outputs ---------------------------------------------------------
    print(f"[5/5] Writing outputs ...", file=sys.stderr, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = csv_path.stem
    summary_path  = out_dir / f"{stem}_summary.csv"
    metadata_path = out_dir / f"{stem}_metadata.txt"

    wide.to_csv(summary_path, index=False)

    with open(metadata_path, "w") as f:
        f.write(f"# NSight Compute profile summary\n")
        f.write(f"# Source file: {csv_path.name}\n")
        f.write(f"# Original rows: {original_rows}\n")
        f.write(f"# Kernel invocations: {len(wide)}\n")
        f.write(f"# Unique kernel names: {wide['Kernel Name'].nunique()}\n")
        f.write(f"# Metric columns: {len(metric_cols)}\n")
        f.write(f"\n## Run-level constants\n")
        for k, v in metadata.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\n## Dropped content\n")
        f.write(f"- NVIDIA advisor rules (prescriptive, not profiling data)\n")
        f.write(f"- Chart-only sections with no metrics: "
                f"{', '.join(sorted(EMPTY_SECTIONS))}\n")
        f.write(f"- Redundant columns: {', '.join(REDUNDANT_COLUMNS)} "
                f"(same info is available as metric rows)\n")
        f.write(f"\n## Unit normalization\n")
        f.write(f"Metric values have been rescaled to SI base units so that\n")
        f.write(f"values for the same metric are comparable across kernels.\n")
        f.write(f"  time  -> seconds (s)\n")
        f.write(f"  freq  -> Hertz (Hz)\n")
        f.write(f"  rate  -> bytes/second (byte/s)\n")
        f.write(f"  size  -> bytes (byte)\n")
        f.write(f"Percentages, cycles, counts, and categorical values kept as-is.\n")
        f.write(f"Each column header is formatted as: SectionTag::MetricName [unit]\n")
        f.write(f"\n## Columns\n")
        for c in meta_cols + metric_cols:
            f.write(f"  {c}\n")

    print(f"  -> {summary_path}", file=sys.stderr, flush=True)
    print(f"  -> {metadata_path}", file=sys.stderr, flush=True)
    return summary_path, metadata_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="NSight Compute CSV file(s)")
    ap.add_argument("-o", "--out-dir", type=Path, default=Path("."), help="Output directory")
    args = ap.parse_args()

    for p in args.inputs:
        if not p.exists():
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            sys.exit(1)
        summarize(p, args.out_dir)


if __name__ == "__main__":
    main()