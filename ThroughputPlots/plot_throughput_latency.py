from __future__ import annotations
#!/usr/bin/env python3
"""
Plot total throughput (left) and end-to-end latency (right) vs. batch size
for AR and diffusion LMs from benchmarking CSVs.

Each CSV is expected to have at least the columns:
    batch_size, latency_mean_s, tokens_per_sec_total

Usage
-----
Default (uses the hardcoded model->path mapping at the bottom of the file):
    python plot_throughput_latency.py

Custom inputs via CLI (repeat --series for each model):
    python plot_throughput_latency.py \
        --series "Llama3-8B (AR)=results_llama3-8b.csv" \
        --series "Dream-7B (Diff.)=results_dream-7b.csv" \
        --series "LLaDA-8B (Diff.)=results_llada-8b.csv" \
        --series "LLaDA 2.1-mini (Diff.)=results_llada2_1-mini.csv" \
        --out-prefix throughput_latency_bs \
        --max-bs 16

Notes
-----
- LLaDA 2.1-mini logs tokens_per_sec_total = 0 because early-stop is disabled
  and realized_out_len_mean = 0. We recompute throughput as
  batch_size * out_len_assumed / latency_mean_s whenever tokens_per_sec_total
  is missing / zero. The default out_len_assumed is 512 tokens.
- Series whose name contains "2.1-mini" are drawn dashed to flag that BS>1
  ran sequentially in that implementation. Adjust SEQUENTIAL_KEYS below
  if you want different behavior.
"""
"""
python plot_throughput_latency.py \
    --series /u/fjy3ws/diffusion_model/PytorchE2E/profile_out/results_llama3-8b_batch_20260506_175738.csv \
    --series /u/fjy3ws/diffusion_model/PytorchE2E/profile_out/results_dream-7b_batch_20260507_002320.csv \
    --series /u/fjy3ws/diffusion_model/PytorchE2E/profile_out/results_llada-8b_batch_20260506_210741.csv \
    --series /u/fjy3ws/diffusion_model/PytorchE2E/profile_out/results_llada2.1-mini_batch_20260508_132252.csv \
    --name "LLaMA 3-8B" \
    --name "Dream 7B" \
    --name "LLaDA 8B" \
    --name "LLaDA2.1-mini" \
    --out-dir /u/fjy3ws/diffusion_model/ThroughputPlots
"""


import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator


# --------------------------------------------------------------------------
# Plot style / palette
# --------------------------------------------------------------------------

# Wong / Okabe-Ito colorblind-safe palette. Cycled in series-input order.
PALETTE: List[str] = [
    "#D55E00",  # vermilion
    "#0072B2",  # blue
    "#009E73",  # green
    "#CC79A7",  # magenta
    "#F0E442",  # yellow
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
    "#000000",  # black
]
MARKERS: List[str] = ["o", "s", "^", "D", "v", "P", "X", "*"]

# Substrings (case-insensitive) that mark a series as "sequential BS" --
# drawn with a dashed linestyle so it's visually distinct.
SEQUENTIAL_KEYS: Tuple[str, ...] = ("2.1-mini",)

RC_PARAMS = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 12,
    "axes.linewidth": 0.8,
    "lines.linewidth": 2.6,
    "lines.markersize": 5.5,
    "pdf.fonttype": 42,  # TrueType, editable in Illustrator
    "ps.fonttype": 42,
}


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------

def load_series(
    path: Path,
    max_bs: int,
    out_len_assumed: int,
) -> pd.DataFrame:
    """Read one benchmarking CSV, clip to max_bs, and patch zero throughput."""
    df = pd.read_csv(path)

    required = {"batch_size", "latency_mean_s"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")

    df = df[df["batch_size"] <= max_bs].copy()
    df = df.sort_values("batch_size").reset_index(drop=True)

    # If tokens_per_sec_total is absent or zero, recompute from latency.
    # This covers the LLaDA 2.1-mini case where realized_out_len_mean = 0.
    if "tokens_per_sec_total" not in df.columns:
        df["tokens_per_sec_total"] = 0.0
    needs_fix = df["tokens_per_sec_total"].fillna(0) <= 0
    df.loc[needs_fix, "tokens_per_sec_total"] = (
        df.loc[needs_fix, "batch_size"] * out_len_assumed
        / df.loc[needs_fix, "latency_mean_s"]
    )
    return df


def parse_series_args(series_args: List[str], names: List[str]) -> Dict[str, Path]:
    """Parse --series args into an ordered dict; --name overrides labels by position."""
    out: Dict[str, Path] = {}
    for i, item in enumerate(series_args):
        if "=" in item:
            label, raw_path = item.split("=", 1)
            label = label.strip()
        else:
            raw_path = item
            label = Path(item.strip()).expanduser().stem
        if i < len(names):
            label = names[i].strip()
        path = Path(raw_path.strip()).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Series '{label}': no such file: {path}")
        out[label] = path
    return out


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------

def style_for(idx: int, label: str) -> dict:
    is_sequential = any(k.lower() in label.lower() for k in SEQUENTIAL_KEYS)
    return {
        "color": PALETTE[idx % len(PALETTE)],
        "marker": MARKERS[idx % len(MARKERS)],
        "ls": "--" if is_sequential else "-",
    }


def make_figure(
    series: Dict[str, pd.DataFrame],
    xticks: List[int],
) -> plt.Figure:
    plt.rcParams.update(RC_PARAMS)

    fig, (ax_tput, ax_lat) = plt.subplots(
        1, 2, figsize=(7.2, 2.3), constrained_layout=True
    )

    int_fmt = FuncFormatter(lambda v, _pos: f"{int(v)}")

    for idx, (label, df) in enumerate(series.items()):
        s = style_for(idx, label)
        common = dict(
            color=s["color"],
            marker=s["marker"],
            linestyle=s["ls"],
            label=label,
            markeredgecolor="white",
            markeredgewidth=0.5,
        )
        ax_tput.plot(df["batch_size"], df["tokens_per_sec_total"], **common)
        ax_lat.plot(df["batch_size"], df["latency_mean_s"], **common)

    # Left: throughput, log-log
    ax_tput.set_xlabel("Batch size")
    ax_tput.set_ylabel("Throughput (tokens/s)")
    # ax_tput.set_title("(a) Throughput scaling")
    ax_tput.set_xscale("log", base=2)
    ax_tput.set_xticks(xticks)
    ax_tput.get_xaxis().set_major_formatter(int_fmt)
    ax_tput.set_yscale("log")
    ax_tput.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
    ax_tput.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax_tput.set_axisbelow(True)

    # Right: latency, log y
    ax_lat.set_xlabel("Batch size")
    ax_lat.set_ylabel("End-to-end latency (s)")
    # ax_lat.set_title("(b) Latency growth")
    ax_lat.set_xscale("log", base=2)
    ax_lat.set_xticks(xticks)
    ax_lat.get_xaxis().set_major_formatter(int_fmt)
    ax_lat.set_yscale("log")
    ax_lat.yaxis.set_major_locator(LogLocator(base=10.0, numticks=10))
    ax_lat.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax_lat.set_axisbelow(True)

    # Shared legend on top, single row
    handles, labels = ax_tput.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        bbox_to_anchor=(0.5, 1.12),
        handlelength=2.2,
        columnspacing=1.6,
    )
    return fig


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

# Default mapping used when --series is not given. Edit paths here if you
# prefer to just run `python plot_throughput_latency.py` with no args.
DEFAULT_SERIES: Dict[str, str] = {
    "Llama3-8B (AR)":         "results_llama3-8b.csv",
    "Dream-7B (Diff.)":       "results_dream-7b.csv",
    "LLaDA-8B (Diff.)":       "results_llada-8b.csv",
    "LLaDA 2.1-mini (Diff.)": "results_llada2_1-mini.csv",
}


def main() -> None:
    _lines = (__doc__ or "").splitlines()
    p = argparse.ArgumentParser(description=_lines[0] if _lines else "")
    p.add_argument(
        "--series", action="append", default=[],
        help="LABEL=PATH or just PATH (repeatable). Overrides DEFAULT_SERIES if given.",
    )
    p.add_argument(
        "--name", action="append", default=[], dest="names",
        help="Display name for each --series in order (repeatable). Overrides any label in LABEL=PATH.",
    )
    p.add_argument("--max-bs", type=int, default=16,
                   help="Clip data to batch_size <= MAX_BS (default: 16)")
    p.add_argument("--xticks", type=int, nargs="+",
                   default=[1, 2, 4, 8, 16],
                   help="X-axis tick positions (default: 1 2 4 8 16)")
    p.add_argument("--out-len-assumed", type=int, default=512,
                   help="Output tokens per sample assumed when "
                        "tokens_per_sec_total is missing/zero (default: 512)")
    p.add_argument("--out-prefix", default="throughput_latency_bs",
                   help="Output filename prefix; writes <prefix>.pdf and <prefix>.png")
    p.add_argument("--out-dir", default=".",
                   help="Directory to write outputs into (default: cwd)")
    args = p.parse_args()

    if args.series:
        series_paths = parse_series_args(args.series, args.names)
    else:
        series_paths = {k: Path(v) for k, v in DEFAULT_SERIES.items()}

    series = {
        label: load_series(path, args.max_bs, args.out_len_assumed)
        for label, path in series_paths.items()
    }

    fig = make_figure(series, xticks=args.xticks)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{args.out_prefix}.pdf"
    png_path = out_dir / f"{args.out_prefix}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")

    # Console summary for sanity-checking numbers after a re-run.
    print("\n=== Throughput (tokens/s, total) ===")
    for label, df in series.items():
        vals = {int(b): round(t, 2)
                for b, t in zip(df["batch_size"], df["tokens_per_sec_total"])}
        print(f"  {label:25s}: {vals}")
    print("\n=== Latency (s) ===")
    for label, df in series.items():
        vals = {int(b): round(t, 2)
                for b, t in zip(df["batch_size"], df["latency_mean_s"])}
        print(f"  {label:25s}: {vals}")


if __name__ == "__main__":
    main()