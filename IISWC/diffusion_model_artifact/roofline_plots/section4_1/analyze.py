"""Load profiling CSVs, aggregate per (model, seq_config), and prepare plotting data."""
import os
import re
import glob
from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = str(REPO_ROOT / "nsight_profiling" / "results" / "roofline_aggregated") + "/"

# ------------------------------------------------------------------
# 1. Parse each filename to identify (model, in_len, out_len, mode)
# ------------------------------------------------------------------
def parse_filename(fname):
    base = os.path.basename(fname)
    # determine model
    if base.startswith("dream_"):
        model = "dream-7b"
    elif base.startswith("llada_"):
        model = "llada-7b"
    elif base.startswith("llada21_mini_"):
        model = "llada2.1-mini"
    elif base.startswith("llama3_"):
        if "_prefill" in base:
            model = "llama3-8b prefill"
        elif "_decode" in base:
            model = "llama3-8b decode"
        else:
            model = "llama3-8b"
    else:
        model = "unknown"

    m_in = re.search(r"_in(\d+)_", base)
    m_out = re.search(r"_out(\d+)_", base)
    in_len = int(m_in.group(1)) if m_in else None
    out_len = int(m_out.group(1)) if m_out else None

    # decode step (if any)
    m_step = re.search(r"decode_step(\d+)", base)
    decode_step = int(m_step.group(1)) if m_step else None

    m_block = re.search(r"_block(\d+)_", base)
    block_size = int(m_block.group(1)) if m_block else None

    return model, in_len, out_len, decode_step, block_size

# ------------------------------------------------------------------
# 2. Load + aggregate every file
# ------------------------------------------------------------------
def load_all():
    rows_overall = []   # one row per file (figure 1)
    rows_kernels = []   # one row per kernel × file (figure 2)
    for fp in sorted(glob.glob(os.path.join(UPLOAD_DIR, "*.csv"))):
        model, in_len, out_len, decode_step, block_size = parse_filename(fp)
        if model == "llada2.1-mini" and "single_step" not in os.path.basename(fp):
            continue

        # Per-figure inclusion filters for llada2.1-mini
        if model == "llada2.1-mini":
            include_fig1 = (in_len == 32 and block_size == 32)
            include_fig2 = (in_len == 1024 and out_len == 1024 and block_size == 32)
        else:
            include_fig1 = True
            include_fig2 = True

        if not include_fig1 and not include_fig2:
            continue

        df = pd.read_csv(fp)

        if include_fig1:
            total_flops = df["total_flops"].sum()
            total_dur = df["total_duration_s"].sum()
            total_bytes = df["dram_bytes"].sum()

            achieved_tflops = total_flops / total_dur / 1e12
            # Use weighted aggregate intensity: flops / bytes (both summed)
            # This is the meaningful "model-level" arithmetic intensity.
            agg_AI = total_flops / total_bytes

            rows_overall.append({
                "model": model,
                "in_len": in_len,
                "out_len": out_len,
                "decode_step": decode_step,
                "total_seq_len": (in_len or 0) + (out_len or 0),
                "achieved_tflops": achieved_tflops,
                "arith_intensity": agg_AI,
                "total_duration_s": total_dur,
                "total_flops": total_flops,
                "total_bytes": total_bytes,
                "filename": os.path.basename(fp),
            })

        # per-kernel rows
        if include_fig2:
            for _, r in df.iterrows():
                rows_kernels.append({
                    "model": model,
                    "in_len": in_len,
                    "out_len": out_len,
                    "decode_step": decode_step,
                    "kernel": r["short_name"],
                    "kernel_type": r["kernel_type"],
                    "pct_time": r["pct_of_total_time"],
                    "achieved_tflops": r["achieved_tflops"],
                    "arith_intensity": r["arithmetic_intensity"],
                    "duration_s": r["total_duration_s"],
                    "filename": os.path.basename(fp),
                })

    return pd.DataFrame(rows_overall), pd.DataFrame(rows_kernels)


if __name__ == "__main__":
    overall_df, kernel_df = load_all()
    print("=== OVERALL (per file) ===")
    print(overall_df.to_string())
    print("\n=== KERNEL distinct kernels ===")
    print(kernel_df["kernel"].value_counts())
    overall_df.to_csv("overall.csv", index=False)
    kernel_df.to_csv("kernels.csv", index=False)