"""
Plot attention-kernel L1 cache hit rate vs. sequence length for 4 models.

Reads raw Nsight Compute results from a CSV (same schema as the provided
`l1_cache_hit_rate_table.csv`) and produces a single line plot with distinct
markers per model.

Sequence-length convention (seqlen = input + output tokens):
  * Llama-3 prefill : seqlen = input length
                      (rows like `llama3_profile_b1_inX_out2016_prefill`)
  * Llama-3 decode  : seqlen = 32 + decode-step index
                      (rows like `llama3_profile_b1_in32_outY_decode_stepY`)
  * Dream / LLaDA / LLaDA 2.1-mini : seqlen = 32 + output tokens
                      (rows like `..._b1_in32_outY_...`)

Usage:
    python plot_l1_hit_rate.py [path/to/l1_cache_hit_rate_table.csv]

If no path is given, defaults to `l1_cache_hit_rate_table.csv` in the cwd.
"""

import re
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# Sequence lengths to plot (in + out)
SEQLENS = [64, 128, 256, 512, 1024, 2048]

# Per-model styling. Order here = legend order.
# Colors picked to match the React preview; tweak freely.
MODEL_STYLES = {
    "Llama-3 (prefill)": {"label": "Llama 3 (prefill)", "color": "#1f4e79", "marker": "o"},
    "Llama-3 (decode)":  {"label": "Llama 3 (decode)",  "color": "#1f4e79", "marker": "s"},
    "Dream":             {"label": "Dream 7B",              "color": "#c0392b", "marker": "^"},
    "LLaDA":             {"label": "LLaDA 8B",              "color": "#0e7c66", "marker": "D"},
    "LLaDA 2.1 Mini":    {"label": "LLaDA2.1 Mini",    "color": "#b8860b", "marker": "v"},
}


# ---------------------------------------------------------------------------
# Parsing: case-name -> (model_label, seqlen)
# ---------------------------------------------------------------------------

# Regexes for each row family. Each one extracts the integers needed to
# compute seqlen and identifies the model.
_PATTERNS = [
    # Llama-3 prefill: llama3_profile_b1_in{N}_out2016_prefill   -> seqlen = N
    (re.compile(r"^llama3_profile_b1_in(?P<inp>\d+)_out\d+_prefill$"),
     "Llama-3 (prefill)",
     lambda m: int(m["inp"])),

    # Llama-3 decode:  llama3_profile_b1_in32_out{Y}_decode_step{Y}  -> seqlen = 32 + Y
    # (the step index lives in `out` and again in `step`; we use `out`)
    (re.compile(r"^llama3_profile_b1_in32_out(?P<out>\d+)_decode_step\d+$"),
     "Llama-3 (decode)",
     lambda m: 32 + int(m["out"])),

    # Dream:  dream_profile_b1_in32_out{Y}_steps32_single_step  -> seqlen = 32 + Y
    (re.compile(r"^dream_profile_b1_in32_out(?P<out>\d+)_steps\d+_single_step$"),
     "Dream",
     lambda m: 32 + int(m["out"])),

    # LLaDA 2.1 mini:  llada21_mini_profile_b1_in32_out{Y}_block32_single_step
    (re.compile(r"^llada21_mini_profile_b1_in32_out(?P<out>\d+)_block\d+_single_step$"),
     "LLaDA 2.1 Mini",
     lambda m: 32 + int(m["out"])),

    # LLaDA (vanilla):  llada_profile_b1_in32_out{Y}_steps8_block{Y}
    # Match this AFTER llada21_mini so the more specific prefix wins.
    (re.compile(r"^llada_profile_b1_in32_out(?P<out>\d+)_steps\d+_block\d+$"),
     "LLaDA",
     lambda m: 32 + int(m["out"])),
]


def parse_case(case_name: str):
    """Return (model_label, seqlen) or None if the row doesn't fit a known family."""
    for pattern, label, seqlen_fn in _PATTERNS:
        m = pattern.match(case_name)
        if m:
            return label, seqlen_fn(m)
    return None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(csv_path: Path) -> pd.DataFrame:
    """Read CSV and return a tidy DataFrame with columns: model, seqlen, l1_hit."""
    raw = pd.read_csv(csv_path)

    rows = []
    for _, r in raw.iterrows():
        parsed = parse_case(r["case"])
        if parsed is None:
            continue  # skip rows that don't match (e.g. seqlen=32-only cases)
        model, seqlen = parsed
        if seqlen not in SEQLENS:
            continue
        rows.append({"model": model, "seqlen": seqlen, "l1_hit": float(r["L1_hit_rate_pct"])})

    df = pd.DataFrame(rows)

    # If a (model, seqlen) appears more than once, keep the mean.
    df = df.groupby(["model", "seqlen"], as_index=False)["l1_hit"].mean()
    return df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot(df: pd.DataFrame, out_path: Path | None = None):
    # Use Times-like serif to match IEEE/IISWC style
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    })

    fig, ax = plt.subplots(figsize=(7.0, 3.5))

    for label, style in MODEL_STYLES.items():
        sub = df[df["model"] == label].sort_values("seqlen")
        if sub.empty:
            continue
        ax.plot(
            sub["seqlen"], sub["l1_hit"],
            color=style["color"],
            marker=style["marker"],
            markersize=6,
            linewidth=1.4,
            linestyle="-",          # straight segments between points
            label=style["label"],
        )

    # Log2-spaced x-axis with explicit ticks
    ax.set_xscale("log", base=2)
    ax.set_xticks(SEQLENS)
    ax.set_xticklabels([str(s) for s in SEQLENS])
    ax.set_xlim(SEQLENS[0] * 0.92, SEQLENS[-1] * 1.08)

    ax.set_ylim(0, 32)
    ax.set_yticks([0, 5, 10, 15, 20, 25, 30])

    ax.set_xlabel("Sequence length (L)")
    ax.set_ylabel("L1 cache hit rate (%)")

    ax.grid(True, which="major", linestyle=":", linewidth=0.7, color="#bbbbbb")
    ax.set_axisbelow(True)

    # Legend on top, 2 rows
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.4,
    )

    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure to {out_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("l1_cache_hit_rate_table.csv")
    if not csv_path.exists():
        sys.exit(f"CSV not found: {csv_path}")

    df = load_data(csv_path)

    # Optional: print the tidy table for sanity-checking
    print(df.pivot(index="seqlen", columns="model", values="l1_hit")
            .reindex(SEQLENS)
            .round(2))

    plot(df, out_path=Path("l1_hit_rate_vs_seqlen.pdf"))


if __name__ == "__main__":
    main()