"""
Kernel execution breakdown — horizontal stacked bar chart.

One bar per model. Stacked percentages on the x-axis, total step time
annotated on the right of each bar. Diffusion models are grouped above
a dashed rule, autoregressive below.

Reads the five Nsight-derived CSVs (one per model) and aggregates kernels
into 8 categories. Edit the `FILES`, `CATEGORIZE`, and `STYLE` blocks
below to adjust.

Usage:
    python plot_kernel_breakdown.py
    python plot_kernel_breakdown.py --out figure.pdf
    python plot_kernel_breakdown.py --uploads /path/to/csv/dir
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory

# --------------------------------------------------------------------------
# 1. Inputs — which CSV is which model, and what order to display them in.
#    The order below is the order bars appear from TOP to BOTTOM.
# --------------------------------------------------------------------------
FILES = [
    ("Dream 7B",       "dream_profile_b1_in1024_out1024_steps32_single_step_roofline_memory_combined_roofline.csv",      "diffusion"),
    ("LLaDA 8B",       "llada_profile_b1_in1024_out1024_steps8_block1024_roofline_memory_combined_roofline.csv",            "diffusion"),
    ("LLaDA2.1-mini",  "llada21_mini_profile_b1_in1024_out1024_block32_single_step_roofline_memory_combined_roofline.csv", "diffusion"),
    ("LLaMA 3 Decode",  "llama3_profile_b1_in1024_out1024_decode_step1024_roofline_memory_combined_roofline.csv",             "ar"),
    ("LLaMA 3 Prefill", "llama3_profile_b1_in2048_out1024_prefill_roofline_memory_combined_roofline.csv",                    "ar"),
]

# --------------------------------------------------------------------------
# 2. Kernel categorization. Returns the bucket name for a given short_name.
# --------------------------------------------------------------------------
def categorize(short_name: str) -> str:
    n = short_name.lower()
    if n == "gemm_linear":
        return "GEMM"
    if n == "attention_fwd":
        return "Attention"
    if n == "elementwise_silu":
        return "SiLU"
    if n == "elementwise_mul":
        return "Elem Mul"
    if "reduce_kernel" in n or n in ("elementwise_pow", "elementwise_rsqrt"):
        return "RMSNorm Ops"
    if n in ("elementwise_add", "elementwise_copy", "memory_cat"):
        return "Resid / Copy"
    if "topk" in n or "sampling" in n:
        return "Sampling"
    return "MISC"

# Stack order — the FIRST entry is drawn at the LEFT of the bar.
CATEGORIES = [
    "GEMM",
    "Attention",
    "SiLU",
    "Elem Mul",
    "RMSNorm Ops",
    "Resid / Copy",
    "Sampling",
    "MISC",
]

# --------------------------------------------------------------------------
# 3. Styling — colors come from the design-system ramps used in the widget.
#    Tweak hex codes here to recolor; tweak FIG_*/FONT_* etc. for sizing.
# --------------------------------------------------------------------------
COLORS = {
    "GEMM":         "#185FA5",  # blue 600
    "Attention":    "#534AB7",  # purple 600
    "SiLU":         "#0F6E56",  # teal 600
    "Elem Mul":     "#1D9E75",  # teal 400
    "RMSNorm Ops":  "#BA7517",  # amber 400
    "Resid / Copy": "#993C1D",  # coral 600
    "Sampling":     "#D4A017",  # warm yellow
    "MISC":         "#888780",  # gray 400
}

STYLE = dict(
    fig_w=12.0,
    fig_h=4.6,
    bar_height=0.62,
    font_family="serif",     # swap to e.g. "Helvetica" or "Arial" if you have it
    font_serif="serif",     # used only for the small "diffusion" / "AR" group labels
    title_size=16,
    label_size=16,
    tick_size=14,
    annot_size=15,
    group_label_size=16,
    legend_size=16,
    text_primary="#222222",
    text_secondary="#5F5E5A",
    text_tertiary="#888780",
    grid_color=(0, 0, 0, 0.06),
    rule_color=(0, 0, 0, 0.28),
    right_pad_pct=12.0,            # extra x-axis room (in % units) for the "143.7 ms" labels
    group_label_x=0.08,           # figure-x position of "diffusion" / "AR" labels (0=left edge, 1=right edge)
)

# --------------------------------------------------------------------------
# 4. Aggregation
# --------------------------------------------------------------------------
def load_breakdown(csv_path: Path):
    """Returns ({category: pct}, total_step_time_seconds)."""
    pct_by_cat = {c: 0.0 for c in CATEGORIES}
    total_dur = 0.0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            cat = categorize(row["short_name"])
            pct_by_cat[cat] += float(row["pct_of_total_time"])
            total_dur += float(row["total_duration_s"])
    return pct_by_cat, total_dur

# --------------------------------------------------------------------------
# 5. Plot
# --------------------------------------------------------------------------
def plot(uploads_dir: Path):
    plt.rcParams.update({
        "font.family": STYLE["font_family"],
        "axes.edgecolor": STYLE["text_secondary"],
        "axes.linewidth": 0.6,
    })

    # Aggregate
    rows = []  # (model_label, group, pcts dict, total_ms)
    for model, fname, group in FILES:
        pcts, total_s = load_breakdown(uploads_dir / fname)
        rows.append((model, group, pcts, total_s * 1000))

    # Top-to-bottom display means we reverse for matplotlib (y grows upward)
    rows_plot = list(reversed(rows))
    n = len(rows_plot)
    y_positions = np.arange(n)

    fig, ax = plt.subplots(figsize=(STYLE["fig_w"], STYLE["fig_h"]))

    # Stack bars
    for model_idx, (_, _, pcts, _) in enumerate(rows_plot):
        left = 0.0
        for cat in CATEGORIES:
            v = pcts[cat]
            if v <= 0:
                continue
            ax.barh(
                y_positions[model_idx], v, left=left,
                height=STYLE["bar_height"],
                color=COLORS[cat], edgecolor="none",
            )
            left += v

    # Right-side total-time annotations
    for model_idx, (_, _, _, total_ms) in enumerate(rows_plot):
        ax.text(
            100 + 1.2, y_positions[model_idx],
            f"{total_ms:.1f} ms",
            va="center", ha="left",
            fontsize=STYLE["annot_size"],
            color=STYLE["text_primary"],
            fontweight="medium",
        )

    # Y-axis: model names
    ax.set_yticks(y_positions)
    ax.set_yticklabels([r[0] for r in rows_plot],
                       fontsize=STYLE["label_size"],
                       color=STYLE["text_primary"])
    ax.tick_params(axis="y", length=0, pad=6)

    # X-axis: percent
    ax.set_xlim(0, 100 + STYLE["right_pad_pct"])
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels([f"{v}%" for v in [0, 20, 40, 60, 80, 100]],
                       fontsize=STYLE["tick_size"],
                       color=STYLE["text_secondary"])
    ax.tick_params(axis="x", length=0, pad=4)

    # Grid: faint vertical lines only, behind bars
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=STYLE["grid_color"], linewidth=0.6)
    ax.yaxis.grid(False)

    # Spines: keep none — cleaner stacked bar look
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)

    # Group separator (between diffusion and AR)
    # Find the boundary in plot coords: between the last "diffusion" and first "ar"
    groups_plot = [r[1] for r in rows_plot]
    boundary_y = None
    for i in range(len(groups_plot) - 1):
        if groups_plot[i] != groups_plot[i + 1]:
            boundary_y = (y_positions[i] + y_positions[i + 1]) / 2
            break
    if boundary_y is not None:
        ax.axhline(boundary_y, xmin=0, xmax=100/(100+STYLE["right_pad_pct"]),
                   color=STYLE["rule_color"], linewidth=0.6,
                   linestyle=(0, (3, 3)))

        # Group labels — use a mixed transform: figure-x (fixed to left edge of
        # the figure) + data-y (tracks the bars). This keeps a constant gap
        # from the figure edge regardless of how wide the y-tick labels grow.
        group_tf = blended_transform_factory(fig.transFigure, ax.transData)
        diff_idxs = [i for i, g in enumerate(groups_plot) if g == "diffusion"]
        ar_idxs   = [i for i, g in enumerate(groups_plot) if g == "ar"]
        gx = STYLE["group_label_x"]
        if diff_idxs:
            ax.text(gx, np.mean([y_positions[i] for i in diff_idxs]),
                    "diffusion", transform=group_tf,
                    ha="left", va="center",
                    fontsize=STYLE["group_label_size"],
                    style="italic",
                    family=STYLE["font_serif"],
                    color=STYLE["text_tertiary"])
        if ar_idxs:
            ax.text(gx, np.mean([y_positions[i] for i in ar_idxs]),
                    "AR", transform=group_tf,
                    ha="left", va="center",
                    fontsize=STYLE["group_label_size"],
                    style="italic",
                    family=STYLE["font_serif"],
                    color=STYLE["text_tertiary"])

    # Legend — custom, above the chart, single row if it fits
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[c], label=c)
                      for c in CATEGORIES]
    leg = ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=4,
        frameon=False,
        fontsize=STYLE["legend_size"],
        handlelength=1.0, handleheight=1.0,
        columnspacing=1.4, handletextpad=0.5,
    )
    for txt in leg.get_texts():
        txt.set_color(STYLE["text_secondary"])

    # Subtitle above the legend
    # fig.text(0.5, 0.965,
    #          "Single-pass kernel time on H100 94GB  ·  1024 in + 1024 out  ·  batch 1",
    #          ha="center", va="top",
    #          fontsize=STYLE["title_size"],
    #          color=STYLE["text_secondary"])

    # Footer note
    # fig.text(0.02, 0.005,
    #          "Each bar = one full forward pass. LLaMA3 Decode is one decode step at position 512.",
    #          ha="left", va="bottom",
    #          fontsize=8.5,
    #          color=STYLE["text_tertiary"])

    plt.subplots_adjust(left=0.27, right=0.92, top=0.78, bottom=0.10)

    for ext in ("pdf", "png"):
        out = Path(f"kernel_breakdown.{ext}")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        print(f"Saved: {out}")

# --------------------------------------------------------------------------
# 6. CLI
# --------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[2]
    p.add_argument("--uploads", type=Path,
                   default=repo_root / "nsight_profiling" / "results" / "roofline_aggregated",
                   help="Directory containing the five profile CSVs")
    args = p.parse_args()
    plot(args.uploads)