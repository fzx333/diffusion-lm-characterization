"""
Plot a 2x2 grid of stacked area charts showing peak HBM breakdown
(weights / KV cache / activations) vs. sequence length for four models.

Layout:
    Llama-3-8B              LLaDA                 (top row)
    Dream                   LLaDA-2.1-mini (profiled)  (bottom row)

Dream's x-axis is capped at 2048 (5 doublings vs. 7 for the other models).
"""

import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

REPO_ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = str(REPO_ROOT / "pytorch_memory" / "profile_out" / "combined_seq_sweep.csv")
OUT_PATH = "hbm_breakdown_seq_sweep_v2.pdf"

LAYOUT = [
    [("llama3", "LLaMA 3-8B"),
     ("llada",  "LLaDA 8B")],
    [("dream",         "Dream 7B"),
     ("llada2.1-mini", "LLaDA2.1-mini")],
]

DREAM_X_MAX = 2048

COLORS = {
    "weights_gb":     "#4C72B0",
    "kv_cache_gb":    "#DD8452",
    "activations_gb": "#55A467",
}
LABELS = {
    "weights_gb":     "Weights",
    "kv_cache_gb":    "KV Cache",
    "activations_gb": "Activations",
}

BAND_FRAC = 0.15
HEADROOM  = 0.05
FIGSIZE   = (10, 5)
DPI       = 180


def y_range(weights_gb: float, peak_max_gb: float) -> tuple[float, float]:
    """
    Compute (y_min, y_max) so the weights band occupies BAND_FRAC of the
    visible panel height and there's HEADROOM above the peak.
    """
    var = peak_max_gb - weights_gb
    y_max = peak_max_gb + var * HEADROOM
    y_min = (weights_gb - BAND_FRAC * y_max) / (1 - BAND_FRAC)
    return y_min, y_max


def main() -> None:
    df = pd.read_csv(CSV_PATH)

    y_ranges = {}
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        y_ranges[model] = y_range(
            weights_gb=sub["weights_gb"].iloc[0],
            peak_max_gb=sub["peak_total_gb"].max(),
        )

    y_ranges["dream"] = (y_ranges["llada"][0], 25)

    all_seq = sorted(df["seq_len"].unique())
    x_min, x_max = min(all_seq), max(all_seq)

    fig = plt.figure(figsize=FIGSIZE)
    gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.50)

    all_axes = [
        [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])],
        [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
    ]

    for r, row_layout in enumerate(LAYOUT):
        for c, (model_key, title) in enumerate(row_layout):
            ax = all_axes[r][c]
            sub = df[df["model"] == model_key].sort_values("seq_len")

            x = sub["seq_len"].values
            w = sub["weights_gb"].values
            k = sub["kv_cache_gb"].values
            a = sub["activations_gb"].values

            ax.stackplot(
                x, w, k, a,
                labels=[LABELS["weights_gb"],
                        LABELS["kv_cache_gb"],
                        LABELS["activations_gb"]],
                colors=[COLORS["weights_gb"],
                        COLORS["kv_cache_gb"],
                        COLORS["activations_gb"]],
                alpha=0.9,
                edgecolor="white",
                linewidth=0.5,
            )

            ax.set_title(title, fontsize=20, fontweight="bold")
            ax.set_xscale("log", base=2)
            ax.set_ylim(*y_ranges[model_key])
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            ax.minorticks_off()

            is_dream = (model_key == "dream")
            xlim_max = DREAM_X_MAX if is_dream else x_max
            seq_ticks = [s for s in all_seq if s <= xlim_max]
            ax.set_xlim(x_min, xlim_max)
            ax.set_xticks(seq_ticks)
            ax.set_xticklabels([str(s) for s in seq_ticks], rotation=30, ha="right", fontsize=13)

            # "Sequence length" axis label only on bottom row
            if r == 1:
                ax.set_xlabel("Sequence length", fontsize=16)

    fig.supylabel("HBM allocated (GB)", fontsize=22)

    handles, leg_labels = all_axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, leg_labels,
        loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, 1.08),
        frameon=False, fontsize=22,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    plt.savefig(OUT_PATH, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
