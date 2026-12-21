import os
import re
import json
from collections import defaultdict
from typing import Dict, Any, List, Tuple

import pandas as pd


# --------- Config ----------
TRACE_DIR = "/bigtemp/fjy3ws/diffusion_models/LLaDA-8B-Instruct"
OUT_XLSX = "./llada_profile_summary.xlsx"

# Prefer to compute total duration from this annotation prefix
ANNOT_PREFIX = "LLADA_GENERATE::"

# If True: store durations in milliseconds in Excel; else microseconds
DURATIONS_IN_MS = True
# ---------------------------


FNAME_RE = re.compile(
    r"""
    ^(?P<model>.+?)_           # model name (greedy minimal)
    b(?P<bsz>\d+)_             # batch size
    in(?P<inlen>\d+)_          # input length
    steps(?P<steps>\d+)_       # steps
    blk(?P<blk>\d+)_           # block length
    gen(?P<gen>\d+)_           # gen length
    (?P<dtype>[^.]+)           # dtype (e.g., bf16)
    \.trace\.json$             # suffix
    """,
    re.VERBOSE
)


def parse_filename(fname: str) -> Dict[str, Any]:
    m = FNAME_RE.match(fname)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fname}")
    d = m.groupdict()
    # Cast numeric fields
    for k in ["bsz", "inlen", "steps", "blk", "gen"]:
        d[k] = int(d[k])
    return {
        "model": d["model"],
        "batch_size": d["bsz"],
        "input_length": d["inlen"],
        "steps": d["steps"],
        "block_length": d["blk"],
        "gen_length": d["gen"],
        "dtype": d["dtype"],
    }


def load_trace(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        obj = json.load(f)
    # Chrome trace can be either {"traceEvents":[...]} or just a list
    if isinstance(obj, dict) and "traceEvents" in obj:
        return obj["traceEvents"]
    if isinstance(obj, list):
        return obj
    raise ValueError(f"Unrecognized trace format in {path}")


def to_number(x) -> float:
    # Some traces store as int/float already; keep robust
    try:
        return float(x)
    except Exception:
        return 0.0


def extract_total_duration_us(events: List[Dict[str, Any]], tag_hint: str) -> float:
    """
    Best-effort total duration (microseconds):
    1) find the user_annotation with name == "LLADA_GENERATE::<tag_hint>" (or prefix match)
    2) else find any user_annotation with name starting with "LLADA_GENERATE::"
    3) else fallback to (max ts+dur - min ts) across all duration events
    """
    # 1) exact match or prefix match
    best = None
    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        if name == f"{ANNOT_PREFIX}{tag_hint}" or name.startswith(f"{ANNOT_PREFIX}{tag_hint}"):
            dur = to_number(e.get("dur", 0))
            if best is None or dur > best:
                best = dur
    if best is not None and best > 0:
        return best

    # 2) any LLADA_GENERATE::
    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        if isinstance(name, str) and name.startswith(ANNOT_PREFIX):
            dur = to_number(e.get("dur", 0))
            if best is None or dur > best:
                best = dur
    if best is not None and best > 0:
        return best

    # 3) fallback: span of timestamps among duration events
    min_ts = None
    max_end = None
    for e in events:
        if e.get("ph") != "X":
            continue
        ts = to_number(e.get("ts", 0))
        dur = to_number(e.get("dur", 0))
        if min_ts is None or ts < min_ts:
            min_ts = ts
        end = ts + dur
        if max_end is None or end > max_end:
            max_end = end
    if min_ts is None or max_end is None:
        return 0.0
    return max(0.0, max_end - min_ts)


def extract_kernel_durations_us(events: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Sum durations for GPU kernel events by kernel name.
    Torch profiler chrome traces typically use cat == "kernel" for GPU kernels.
    """
    kernel_sum = defaultdict(float)
    for e in events:
        if e.get("ph") != "X":
            continue
        if e.get("cat") != "kernel":
            continue
        name = e.get("name", "")
        if not name:
            continue
        kernel_sum[name] += to_number(e.get("dur", 0))
    return dict(kernel_sum)


def maybe_convert(us: float) -> float:
    return us / 1000.0 if DURATIONS_IN_MS else us


def main():
    if not os.path.isdir(TRACE_DIR):
        raise FileNotFoundError(f"Trace directory not found: {TRACE_DIR}")

    trace_files = sorted([f for f in os.listdir(TRACE_DIR) if f.endswith(".trace.json")])
    if not trace_files:
        raise RuntimeError(f"No .trace.json files found in {TRACE_DIR}")

    rows = []
    all_kernel_names = set()

    # First pass: parse each file, collect kernel names
    per_file_kernel = {}  # fname -> {kernel: dur_us}
    per_file_totals = {}  # fname -> (total_us, kernel_total_us, cpu_overhead_us)

    for fname in trace_files:
        print(f"Processing {fname}...", flush=True)
        path = os.path.join(TRACE_DIR, fname)

        cfg = parse_filename(fname)  # may raise if pattern mismatch
        events = load_trace(path)

        # Use filename (minus suffix) as hint for annotation matching
        tag_hint = fname.replace(".trace.json", "")

        total_us = extract_total_duration_us(events, tag_hint=tag_hint)
        kmap = extract_kernel_durations_us(events)
        kernel_total_us = sum(kmap.values())
        cpu_overhead_us = max(0.0, total_us - kernel_total_us)

        per_file_kernel[fname] = kmap
        per_file_totals[fname] = (total_us, kernel_total_us, cpu_overhead_us)
        all_kernel_names.update(kmap.keys())

        row = dict(cfg)
        row["file"] = fname
        row["total_duration"] = maybe_convert(total_us)
        row["gpu_kernel_total"] = maybe_convert(kernel_total_us)
        row["cpu_overhead_est"] = maybe_convert(cpu_overhead_us)
        rows.append(row)

    # Build a wide dataframe with kernel columns
    kernel_names_sorted = sorted(all_kernel_names)

    df = pd.DataFrame(rows)

    # Add kernel columns initialized to 0
    for k in kernel_names_sorted:
        df[k] = 0.0

    # Fill kernel sums per file
    for idx, r in df.iterrows():
        fname = r["file"]
        kmap = per_file_kernel.get(fname, {})
        for k, dur_us in kmap.items():
            df.at[idx, k] = maybe_convert(dur_us)

    # Helpful ordering: config first, then totals, then kernels
    base_cols = [
        "file", "model", "dtype",
        "batch_size", "input_length", "steps", "block_length", "gen_length",
        "total_duration", "gpu_kernel_total", "cpu_overhead_est"
    ]
    other_cols = [c for c in df.columns if c not in base_cols]
    df = df[base_cols + other_cols]

    # Write Excel
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        sheet_name = "summary_ms" if DURATIONS_IN_MS else "summary_us"
        df.to_excel(writer, index=False, sheet_name=sheet_name)

    unit = "ms" if DURATIONS_IN_MS else "us"
    print(f"Saved: {OUT_XLSX}")
    print(f"Rows: {len(df)}  | Kernel columns: {len(kernel_names_sorted)}  | Durations in: {unit}")


if __name__ == "__main__":
    main()
