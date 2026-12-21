import os
import re
import json
from collections import defaultdict
from typing import Dict, Any, List, Tuple

import pandas as pd


# --------- Config ----------
TRACE_DIR = "/bigtemp/fjy3ws/diffusion_models/LLaDA-8B-Instruct"
OUT_XLSX = "./llada_profile_summary_compact.xlsx"

ANNOT_PREFIX = "LLADA_GENERATE::"
DURATIONS_IN_MS = True
TOPK = 5

FLUSH_EVERY = 10  # <-- flush checkpoint every N new traces

# If True: rename summary duration columns like "total_duration" -> "total_duration (ms)".
# WARNING: this will break plotting scripts that expect old names unless you update them.
RENAME_SUMMARY_DURATION_COLS_WITH_UNIT = False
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

META_COLS = ["file", "model", "dtype", "batch_size", "input_length", "steps", "block_length", "gen_length"]


# ---------------- Kernel categorization ----------------
RE_GEMM = re.compile(
    r"(?:^nvjet_tst_)|(?:\bcublas\b)|(?:\bcublasLt\b)|(?:cutlass)|(?:splitKreduce)|(?:gemm)|(?:wgmma)|(?:mma)",
    re.IGNORECASE
)
RE_GEMV = re.compile(r"\bgemv\b|\bsgemv\b|\bcublasgemv\b|\bspmv\b", re.IGNORECASE)

RE_ATTN = re.compile(
    r"(?:pytorch_flash::flash_)|(?:\bflash\b)|(?:scaled[_ ]dot[_ ]product)|(?:sdpa)|(?:fmha)|(?:softmax)|(?:cunn_SoftMaxForward)",
    re.IGNORECASE
)

RE_ELEMWISE = re.compile(
    r"(?:elementwise_kernel)|(?:vectorized_elementwise_kernel)|(?:unrolled_elementwise_kernel)|"
    r"(?:where_kernel)|(?:rsqrt_kernel)|(?:silu_kernel)|(?:gelu)|(?:relu)|(?:tanh)|(?:exp)|(?:log)|(?:pow)|"
    r"(?:bfloat16_copy_kernel)|(?:direct_copy_kernel)|(?:copy_kernel)",
    re.IGNORECASE
)


# -------------------------------- Utilities --------------------------------

def unit_str() -> str:
    return "ms" if DURATIONS_IN_MS else "us"


def unit_suffix() -> str:
    return f" ({unit_str()})"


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


def load_trace(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "traceEvents" in obj:
        return obj["traceEvents"]
    if isinstance(obj, list):
        return obj
    raise ValueError(f"Unrecognized trace format in {path}")


def to_number(x) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def maybe_convert(us: float) -> float:
    return us / 1000.0 if DURATIONS_IN_MS else us


def extract_total_duration_us(events: List[Dict[str, Any]], tag_hint: str) -> float:
    # 1) exact/prefix match on LLADA_GENERATE::<tag_hint>
    best = None
    target = f"{ANNOT_PREFIX}{tag_hint}"
    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        if not isinstance(name, str):
            continue
        if name == target or name.startswith(target):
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

    # 3) fallback: span of all duration events
    min_ts, max_end = None, None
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


def sum_durations_by_cat_us(events: List[Dict[str, Any]], cat_value: str) -> float:
    s = 0.0
    for e in events:
        if e.get("ph") != "X":
            continue
        if e.get("cat") == cat_value:
            s += to_number(e.get("dur", 0))
    return s


def extract_kernel_durations_us(events: List[Dict[str, Any]]) -> Dict[str, float]:
    kernel_sum = defaultdict(float)
    for e in events:
        if e.get("ph") != "X":
            continue
        if e.get("cat") != "kernel":
            continue
        name = e.get("name", "")
        if name:
            kernel_sum[name] += to_number(e.get("dur", 0))
    return dict(kernel_sum)


def categorize_kernels(kernel_dur_us: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
    gemm_like, attn_like, elem_like, other = {}, {}, {}, {}
    for k, dur in kernel_dur_us.items():
        if RE_ATTN.search(k):
            attn_like[k] = dur
        elif RE_ELEMWISE.search(k):
            elem_like[k] = dur
        elif RE_GEMM.search(k) and (not RE_GEMV.search(k)):
            gemm_like[k] = dur
        else:
            other[k] = dur
    return gemm_like, attn_like, elem_like, other


def topk_candidates_with_groups(
    gemm_like: Dict[str, float],
    attn_like: Dict[str, float],
    elem_like: Dict[str, float],
    other_kernels: Dict[str, float],
    topk: int
) -> Tuple[List[Tuple[str, float]], float]:
    candidates = [
        ("GEMM_like", sum(gemm_like.values())),
        ("Attention_like", sum(attn_like.values())),
        ("Elementwise_like", sum(elem_like.values())),
    ]
    candidates.extend(other_kernels.items())
    candidates.sort(key=lambda x: x[1], reverse=True)
    top = candidates[:topk]
    other_total = sum(d for _, d in candidates[topk:])
    return top, other_total


def rename_summary_duration_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    u = unit_str()
    def should_rename(c: str) -> bool:
        return (
            c.endswith("_dur")
            or c.endswith("_total")
            or c in {
                "total_duration",
                "gpu_kernel_total",
                "cpu_overhead_est",
                "gemm_like_total",
                "attention_like_total",
                "elementwise_like_total",
                "other_gpu_total",
                "gpu_memcpy_total",
                "gpu_memset_total",
                "other_kernels_total",
            }
        )
    rename_map = {c: f"{c} ({u})" for c in df.columns if should_rename(c)}
    return df.rename(columns=rename_map)


def read_existing(path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    New-format reader only:
      - summary_{unit}
      - gemm_breakdown_{unit} (wide)
      - attention_breakdown_{unit} (wide)
      - elementwise_breakdown_{unit} (wide)
    """
    u = unit_str()
    sname = f"summary_{u}"
    gname = f"gemm_breakdown_{u}"
    aname = f"attention_breakdown_{u}"
    ename = f"elementwise_breakdown_{u}"

    if not os.path.exists(path):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    xls = pd.ExcelFile(path)
    def safe(sheet: str) -> pd.DataFrame:
        return pd.read_excel(path, sheet_name=sheet) if sheet in xls.sheet_names else pd.DataFrame()
    return safe(sname), safe(gname), safe(aname), safe(ename)


def merge_wide_breakdown(df_old: pd.DataFrame, df_new: pd.DataFrame) -> pd.DataFrame:
    """
    Merge two wide breakdown DFs by meta columns. Kernel columns are summed (in case duplicates ever occur).
    """
    if df_old.empty:
        return df_new
    if df_new.empty:
        return df_old

    # Ensure all meta columns exist
    for c in META_COLS:
        if c not in df_old.columns:
            df_old[c] = ""
        if c not in df_new.columns:
            df_new[c] = ""

    df = pd.concat([df_old, df_new], ignore_index=True)

    # Identify numeric kernel columns
    kernel_cols = [c for c in df.columns if c not in META_COLS]
    for c in kernel_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Group by meta, sum kernel columns
    df = df.groupby(META_COLS, as_index=False)[kernel_cols].sum()
    return df


def flush_to_excel(
    df_summary_old: pd.DataFrame,
    df_gemm_old: pd.DataFrame,
    df_attn_old: pd.DataFrame,
    df_elem_old: pd.DataFrame,
    summary_rows_batch: List[Dict[str, Any]],
    gemm_rows_batch: List[Dict[str, Any]],
    attn_rows_batch: List[Dict[str, Any]],
    elem_rows_batch: List[Dict[str, Any]],
):
    u = unit_str()

    df_summary_new = pd.DataFrame(summary_rows_batch)
    df_gemm_new = pd.DataFrame(gemm_rows_batch)
    df_attn_new = pd.DataFrame(attn_rows_batch)
    df_elem_new = pd.DataFrame(elem_rows_batch)

    # Merge summary: concat + drop duplicates by file
    if df_summary_old.empty:
        df_summary = df_summary_new
    else:
        df_summary = pd.concat([df_summary_old, df_summary_new], ignore_index=True)

    if not df_summary.empty and "file" in df_summary.columns:
        df_summary = df_summary.drop_duplicates(subset=["file"], keep="first").reset_index(drop=True)

    # Merge wide breakdowns
    df_gemm = merge_wide_breakdown(df_gemm_old, df_gemm_new)
    df_attn = merge_wide_breakdown(df_attn_old, df_attn_new)
    df_elem = merge_wide_breakdown(df_elem_old, df_elem_new)

    # Keep summary column order like your original script
    base_cols = [
        "file", "model", "dtype",
        "batch_size", "input_length", "steps", "block_length", "gen_length",
        "total_duration",
        "gpu_kernel_total", "cpu_overhead_est",
        "gemm_like_total", "attention_like_total", "elementwise_like_total",
        "other_gpu_total", "gpu_memcpy_total", "gpu_memset_total",
    ]
    top_cols = []
    for i in range(TOPK):
        top_cols += [f"top{i+1}_name", f"top{i+1}_dur"]
    tail_cols = ["other_kernels_total"]

    for c in base_cols + top_cols + tail_cols:
        if c not in df_summary.columns:
            df_summary[c] = "" if c.endswith("_name") or c in {"dtype", "model"} else 0.0
    df_summary = df_summary[base_cols + top_cols + tail_cols]

    if RENAME_SUMMARY_DURATION_COLS_WITH_UNIT:
        df_summary = rename_summary_duration_columns(df_summary)

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        df_summary.to_excel(writer, index=False, sheet_name=f"summary_{u}")
        df_gemm.to_excel(writer, index=False, sheet_name=f"gemm_breakdown_{u}")
        df_attn.to_excel(writer, index=False, sheet_name=f"attention_breakdown_{u}")
        df_elem.to_excel(writer, index=False, sheet_name=f"elementwise_breakdown_{u}")

    return df_summary, df_gemm, df_attn, df_elem


# -------------------------------- Main --------------------------------

def main():
    if not os.path.isdir(TRACE_DIR):
        raise FileNotFoundError(f"Trace directory not found: {TRACE_DIR}")

    # Load existing (new format only)
    df_summary, df_gemm, df_attn, df_elem = read_existing(OUT_XLSX)

    processed_files = set()
    if not df_summary.empty and "file" in df_summary.columns:
        processed_files = set(df_summary["file"].astype(str).tolist())

    all_files = sorted([f for f in os.listdir(TRACE_DIR) if f.endswith(".trace.json")])
    if not all_files:
        raise RuntimeError(f"No .trace.json files found in {TRACE_DIR}")

    new_files = [f for f in all_files if f not in processed_files]
    if not new_files:
        print(f"No new trace files to process. Excel already has {len(processed_files)} files.")
        return

    u = unit_str()
    suf = unit_suffix()

    summary_rows_batch = []
    gemm_rows_batch = []
    attn_rows_batch = []
    elem_rows_batch = []

    processed_in_run = 0

    for idx, fname in enumerate(new_files, start=1):
        print(f"Processing {fname} ({idx}/{len(new_files)})...", flush=True)

        try:
            cfg = parse_filename(fname)
        except ValueError as e:
            print(f"[WARN] Skipping unexpected filename: {fname} ({e})")
            continue

        path = os.path.join(TRACE_DIR, fname)
        try:
            events = load_trace(path)
        except Exception as e:
            print(f"[WARN] Skipping unreadable trace: {fname} ({e})")
            continue

        tag_hint = fname.replace(".trace.json", "")

        total_us = extract_total_duration_us(events, tag_hint)
        kernel_map = extract_kernel_durations_us(events)

        memcpy_us = sum_durations_by_cat_us(events, "gpu_memcpy") + sum_durations_by_cat_us(events, "memcpy")
        memset_us = sum_durations_by_cat_us(events, "gpu_memset") + sum_durations_by_cat_us(events, "memset")

        kernel_total_us = sum(kernel_map.values())

        gemm_like, attn_like, elem_like, other_kernels = categorize_kernels(kernel_map)

        gemm_total_us = sum(gemm_like.values())
        attn_total_us = sum(attn_like.values())
        elem_total_us = sum(elem_like.values())

        top_list, other_kernels_total_us = topk_candidates_with_groups(
            gemm_like, attn_like, elem_like, other_kernels, TOPK
        )

        gpu_total_us = kernel_total_us + memcpy_us + memset_us
        cpu_overhead_us = max(0.0, total_us - gpu_total_us)

        # ---- summary row
        row = dict(cfg)
        row["total_duration"] = maybe_convert(total_us)
        row["gpu_kernel_total"] = maybe_convert(kernel_total_us)
        row["cpu_overhead_est"] = maybe_convert(cpu_overhead_us)

        row["gemm_like_total"] = maybe_convert(gemm_total_us)
        row["attention_like_total"] = maybe_convert(attn_total_us)
        row["elementwise_like_total"] = maybe_convert(elem_total_us)

        for i in range(TOPK):
            if i < len(top_list):
                nm, dur = top_list[i]
                row[f"top{i+1}_name"] = nm
                row[f"top{i+1}_dur"] = maybe_convert(dur)
            else:
                row[f"top{i+1}_name"] = ""
                row[f"top{i+1}_dur"] = 0.0

        row["other_kernels_total"] = maybe_convert(other_kernels_total_us)
        row["gpu_memcpy_total"] = maybe_convert(memcpy_us)
        row["gpu_memset_total"] = maybe_convert(memset_us)
        row["other_gpu_total"] = row["other_kernels_total"] + row["gpu_memcpy_total"] + row["gpu_memset_total"]

        summary_rows_batch.append(row)

        # ---- breakdown wide rows (one row per trace, kernel columns with "(ms)")
        meta = {k: cfg[k] for k in META_COLS}

        gemm_row = dict(meta)
        for k, dur_us in gemm_like.items():
            gemm_row[f"{k}{suf}"] = maybe_convert(dur_us)
        gemm_rows_batch.append(gemm_row)

        attn_row = dict(meta)
        for k, dur_us in attn_like.items():
            attn_row[f"{k}{suf}"] = maybe_convert(dur_us)
        attn_rows_batch.append(attn_row)

        elem_row = dict(meta)
        for k, dur_us in elem_like.items():
            elem_row[f"{k}{suf}"] = maybe_convert(dur_us)
        elem_rows_batch.append(elem_row)

        processed_in_run += 1

        # ---- flush checkpoint
        if processed_in_run % FLUSH_EVERY == 0:
            print(f"Flushing checkpoint after {processed_in_run} traces...", flush=True)
            df_summary, df_gemm, df_attn, df_elem = flush_to_excel(
                df_summary, df_gemm, df_attn, df_elem,
                summary_rows_batch, gemm_rows_batch, attn_rows_batch, elem_rows_batch
            )
            # Clear batch buffers
            summary_rows_batch.clear()
            gemm_rows_batch.clear()
            attn_rows_batch.clear()
            elem_rows_batch.clear()

    # Final flush remaining
    if summary_rows_batch:
        print(f"Final flush of remaining {len(summary_rows_batch)} traces...", flush=True)
        df_summary, df_gemm, df_attn, df_elem = flush_to_excel(
            df_summary, df_gemm, df_attn, df_elem,
            summary_rows_batch, gemm_rows_batch, attn_rows_batch, elem_rows_batch
        )

    print(f"Done. Saved: {OUT_XLSX}")
    print(f"Total traces in summary: {len(df_summary)}")
    print(f"GEMM breakdown shape: {df_gemm.shape}")
    print(f"ATTN breakdown shape: {df_attn.shape}")
    print(f"ELEM breakdown shape: {df_elem.shape}")
    print(f"Durations unit: {u}")


if __name__ == "__main__":
    main()
