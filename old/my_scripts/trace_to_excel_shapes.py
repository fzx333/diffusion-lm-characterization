import os
import re
import json
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional

import pandas as pd


# --------- Config ----------
TRACE_DIR = "/bigtemp/fjy3ws/diffusion_models/LLaDA-8B-Instruct"
OUT_XLSX = "./llada_profile_shapes.xlsx"

DURATIONS_IN_MS = True

# Which categories to treat as "CPU ops"
CPU_OP_CATS = {"cpu_op"}  # sometimes other cats exist; keep strict by default

# How many "top" shapes to store in the per-file summary (as readable strings)
TOPK_SUMMARY_SHAPES = 10
# ---------------------------


# Filename pattern: <model>_b1_in128_steps128_blk256_gen256_bf16.trace.json
FNAME_RE = re.compile(
    r"""
    ^(?P<model>.+?)_
    b(?P<bsz>\d+)_
    in(?P<inlen>\d+)_
    steps(?P<steps>\d+)_
    blk(?P<blk>\d+)_
    gen(?P<gen>\d+)_
    (?P<dtype>[^.]+)
    \.trace\.json$
    """,
    re.VERBOSE
)


def maybe_convert(us: float) -> float:
    return us / 1000.0 if DURATIONS_IN_MS else us


def to_number(x) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def parse_filename(fname: str) -> Dict[str, Any]:
    m = FNAME_RE.match(fname)
    if not m:
        raise ValueError(f"Filename does not match expected pattern: {fname}")
    d = m.groupdict()
    for k in ["bsz", "inlen", "steps", "blk", "gen"]:
        d[k] = int(d[k])
    return {
        "file": fname,
        "model": d["model"],
        "dtype": d["dtype"],
        "batch_size": d["bsz"],
        "input_length": d["inlen"],
        "steps": d["steps"],
        "block_length": d["blk"],
        "gen_length": d["gen"],
    }


def load_trace_events(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "traceEvents" in obj:
        return obj["traceEvents"]
    if isinstance(obj, list):
        return obj
    raise ValueError(f"Unrecognized trace format in {path}")


def safe_json_str(x: Any, max_len: int = 400) -> str:
    """
    Convert possibly-nested structures to a compact, stable string.
    """
    if x is None:
        return ""
    try:
        s = json.dumps(x, separators=(",", ":"), ensure_ascii=False)
    except Exception:
        s = str(x)
    if len(s) > max_len:
        s = s[:max_len] + "…"
    return s


def extract_shape_fields(args: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    Tries to extract:
      - dims
      - strides
      - dtypes
    from profiler "args". Key names vary across PyTorch versions.
    Returns three strings (possibly empty).
    """

    # Dims: most common key is "Input Dims"
    dims = (
        args.get("Input Dims")
        or args.get("input_dims")
        or args.get("Inputs Dims")
        or args.get("Input Sizes")
        or args.get("input_sizes")
    )

    # Strides: most common key is "Input Strides"
    strides = (
        args.get("Input Strides")
        or args.get("input_strides")
        or args.get("Inputs Strides")
    )

    # Dtypes: can show up under a variety of names (and sometimes inside "Concrete Inputs")
    dtypes = (
        args.get("Input Dtypes")
        or args.get("input_dtypes")
        or args.get("Dtypes")
        or args.get("dtypes")
    )

    # Sometimes dtype appears per input as part of "Concrete Inputs"
    if dtypes is None:
        ci = args.get("Concrete Inputs") or args.get("concrete_inputs")
        # We don't want to over-parse; just record a compact representation
        if ci is not None:
            # Heuristic: store a compact string; often includes dtype tokens like "BFloat16"
            ci_s = safe_json_str(ci, max_len=250)
            if any(tok in ci_s for tok in ["Float", "Half", "BFloat", "Int", "Bool", "Long", "Double"]):
                dtypes = ci_s

    return safe_json_str(dims), safe_json_str(strides), safe_json_str(dtypes)


def extract_cpuop_shape_aggregates(events: List[Dict[str, Any]]) -> Tuple[Dict[Tuple[str, str, str, str], Dict[str, float]], Dict[str, float]]:
    """
    Aggregates CPU op events by (op_name, dims_str, strides_str, dtypes_str)
    Returns:
      agg: dict keyed by signature -> {"count":..., "total_us":...}
      totals: {"cpuop_total_us":..., "cpuop_with_shape_us":..., "cpuop_with_shape_count":..., "cpuop_count":...}
    """
    agg = defaultdict(lambda: {"count": 0.0, "total_us": 0.0})
    totals = {
        "cpuop_total_us": 0.0,
        "cpuop_count": 0.0,
        "cpuop_with_shape_us": 0.0,
        "cpuop_with_shape_count": 0.0,
    }

    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat not in CPU_OP_CATS:
            continue

        dur_us = to_number(e.get("dur", 0))
        name = e.get("name", "")
        if not isinstance(name, str) or not name:
            continue

        totals["cpuop_total_us"] += dur_us
        totals["cpuop_count"] += 1

        args = e.get("args", {})
        if not isinstance(args, dict):
            args = {}

        dims_s, strides_s, dtypes_s = extract_shape_fields(args)

        # Consider it a "shape-known" event if we got dims or strides (dtype alone is noisy)
        has_shape = bool(dims_s) or bool(strides_s)

        if has_shape:
            totals["cpuop_with_shape_us"] += dur_us
            totals["cpuop_with_shape_count"] += 1

        sig = (name, dims_s, strides_s, dtypes_s)
        agg[sig]["count"] += 1
        agg[sig]["total_us"] += dur_us

    return dict(agg), totals


def read_existing_excel(path: str, unit: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (shape_summary_df, op_shapes_df) if present; else empty DFs.
    """
    if not os.path.exists(path):
        return pd.DataFrame(), pd.DataFrame()

    summary_sheet = f"shape_summary_{unit}"
    shapes_sheet = f"op_shapes_{unit}"

    xls = pd.ExcelFile(path)
    df_summary = pd.read_excel(path, sheet_name=summary_sheet) if summary_sheet in xls.sheet_names else pd.DataFrame()
    df_shapes = pd.read_excel(path, sheet_name=shapes_sheet) if shapes_sheet in xls.sheet_names else pd.DataFrame()
    return df_summary, df_shapes


def main():
    if not os.path.isdir(TRACE_DIR):
        raise FileNotFoundError(f"Trace directory not found: {TRACE_DIR}")

    unit = "ms" if DURATIONS_IN_MS else "us"

    df_summary_old, df_shapes_old = read_existing_excel(OUT_XLSX, unit)

    processed_files = set()
    if not df_summary_old.empty and "file" in df_summary_old.columns:
        processed_files = set(df_summary_old["file"].astype(str).tolist())

    all_files = sorted([f for f in os.listdir(TRACE_DIR) if f.endswith(".trace.json")])
    if not all_files:
        raise RuntimeError(f"No .trace.json files found in {TRACE_DIR}")

    new_files = [f for f in all_files if f not in processed_files]
    if not new_files:
        print(f"No new trace files to process. Excel already has {len(processed_files)} files.")
        return

    summary_rows = []
    shape_rows = []

    for fname in new_files:
        try:
            cfg = parse_filename(fname)
        except ValueError as e:
            print(f"[WARN] Skipping unexpected filename: {fname} ({e})")
            continue

        path = os.path.join(TRACE_DIR, fname)
        try:
            events = load_trace_events(path)
        except Exception as e:
            print(f"[WARN] Skipping unreadable trace: {fname} ({e})")
            continue

        agg, totals = extract_cpuop_shape_aggregates(events)

        # Build long-format rows (one per unique signature)
        for (op_name, dims_s, strides_s, dtypes_s), v in agg.items():
            count = int(v["count"])
            total_us = float(v["total_us"])
            row = {
                **cfg,
                "op_name": op_name,
                "input_dims": dims_s,
                "input_strides": strides_s,
                "input_dtypes": dtypes_s,
                "count": count,
                "total_cpu_time": maybe_convert(total_us),
                "avg_cpu_time": maybe_convert(total_us / max(count, 1)),
            }
            shape_rows.append(row)

        # Per-file summary (compact)
        # Take top-K signatures by CPU time for easy reading
        sigs_sorted = sorted(
            agg.items(),
            key=lambda kv: kv[1]["total_us"],
            reverse=True
        )[:TOPK_SUMMARY_SHAPES]

        top_shapes_readable = []
        for (op_name, dims_s, strides_s, dtypes_s), v in sigs_sorted:
            top_shapes_readable.append(
                f"{op_name} | dims={dims_s or 'NA'} | strides={strides_s or 'NA'} | dtypes={dtypes_s or 'NA'} | "
                f"cnt={int(v['count'])} | cpu={maybe_convert(float(v['total_us'])):.3f}{unit}"
            )

        summary_rows.append({
            **cfg,
            "cpuop_total_time": maybe_convert(totals["cpuop_total_us"]),
            "cpuop_count": int(totals["cpuop_count"]),
            "cpuop_with_shape_time": maybe_convert(totals["cpuop_with_shape_us"]),
            "cpuop_with_shape_count": int(totals["cpuop_with_shape_count"]),
            "unique_op_shape_signatures": len(agg),
            "top_shapes": "\n".join(top_shapes_readable),
        })

    df_summary_new = pd.DataFrame(summary_rows)
    df_shapes_new = pd.DataFrame(shape_rows)

    # Merge old + new
    df_summary = pd.concat([df_summary_old, df_summary_new], ignore_index=True) if not df_summary_old.empty else df_summary_new
    df_shapes = pd.concat([df_shapes_old, df_shapes_new], ignore_index=True) if not df_shapes_old.empty else df_shapes_new

    # Dedup summary by file
    if not df_summary.empty and "file" in df_summary.columns:
        df_summary = df_summary.drop_duplicates(subset=["file"], keep="first").reset_index(drop=True)

    # Make sure core columns exist even if schema evolved
    summary_cols = [
        "file", "model", "dtype",
        "batch_size", "input_length", "steps", "block_length", "gen_length",
        "cpuop_total_time", "cpuop_count",
        "cpuop_with_shape_time", "cpuop_with_shape_count",
        "unique_op_shape_signatures",
        "top_shapes",
    ]
    for c in summary_cols:
        if c not in df_summary.columns:
            df_summary[c] = "" if c == "top_shapes" else 0

    df_summary = df_summary[summary_cols]

    # Write
    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        df_summary.to_excel(writer, index=False, sheet_name=f"shape_summary_{unit}")
        df_shapes.to_excel(writer, index=False, sheet_name=f"op_shapes_{unit}")

    print(f"Saved: {OUT_XLSX}")
    print(f"New traces processed: {len(df_summary_new)}")
    print(f"Total traces in summary: {len(df_summary)}")
    print(f"Total op-shape rows: {len(df_shapes)}")
    print(f"Durations unit: {unit}")


if __name__ == "__main__":
    main()
