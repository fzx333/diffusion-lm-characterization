"""
Stacked area chart showing peak HBM breakdown (weights / KV cache / activations)
vs. block size for LLaDA-2.1-mini (analytical).

Style matches the subplots in memory_plots/capacity_seq_sweep/hbm_capacity_breakdown.py.
"""

import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 16

REPO_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = str(REPO_ROOT / "pytorch_memory" / "profile_out" / "llada2_analytical_block_sweep.csv")
OUT_PATH = "hbm_block_sweep.pdf"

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
FIGSIZE   = (6, 4.5)
DPI       = 180


def y_range(weights_gb: float, peak_max_gb: float) -> tuple[float, float]:
    var = peak_max_gb - weights_gb
    y_max = peak_max_gb + var * HEADROOM
    y_min = (weights_gb - BAND_FRAC * y_max) / (1 - BAND_FRAC)
    return y_min, y_max


def main() -> None:
    df = pd.read_csv(CSV_PATH).sort_values("block_size")

    x = df["block_size"].values
    w = df["weights_gb"].values
    k = df["kv_per_block_gb"].values
    a = df["act_spike_gb"].values

    ymin, ymax = y_range(
        weights_gb=df["weights_gb"].iloc[0],
        peak_max_gb=df["peak_total_gb"].max(),
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.stackplot(
        x, w, k, a,
        labels=[LABELS["weights_gb"], LABELS["kv_cache_gb"], LABELS["activations_gb"]],
        colors=[COLORS["weights_gb"], COLORS["kv_cache_gb"], COLORS["activations_gb"]],
        alpha=0.9,
        edgecolor="white",
        linewidth=0.5,
    )

    ax.set_title("LLaDA-2.1-mini (analytical)", fontsize=16, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x], rotation=45, ha="right")
    ax.set_xlabel("Block size (tokens)", fontsize=16)
    ax.set_ylabel("HBM allocated (GB)", fontsize=16)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.minorticks_off()

    handles, leg_labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, leg_labels,
        loc="upper center", ncol=3,
        bbox_to_anchor=(0.5, 1.01),
        frameon=False, fontsize=14,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    os.makedirs(os.path.dirname(OUT_PATH) or ".", exist_ok=True)
    plt.savefig(OUT_PATH, dpi=DPI, bbox_inches="tight")
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
