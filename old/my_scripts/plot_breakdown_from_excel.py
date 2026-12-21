import os
import pandas as pd
import matplotlib.pyplot as plt


EXCEL_PATH = "./llada_profile_summary_compact.xlsx"
SHEET_NAME = "summary_ms"
OUT_PNG = "./my_plots/llada_kernel_breakdown_bsz4_8_in128_steps1024.png"

# ---- Filters
BATCH_SIZES_FILTER = [4, 8]
ENABLE_BATCH_SIZES_FILTER = True

STEPS_FILTER = [1024]
ENABLE_STEPS_FILTER = True

INPUT_LENGTHS_FILTER = [128]
ENABLE_INPUT_LENGTHS_FILTER = False

OUTPUT_LENGTHS_FILTER = [128, 256]
ENABLE_OUTPUT_LENGTHS_FILTER = False

# ---- Grouping controls
GROUP_BY_INPUT_LENGTH = True   # if False: groups only by batch_size

# ---- Stack columns (ms)
STACK_COLS = [
    "gemm_like_total",
    "attention_like_total",
    "elementwise_like_total",
    "other_gpu_total",
    "cpu_overhead_est",
]

# ---- Visual spacing
BAR_WIDTH = 0.8
INTRA_GROUP_GAP = 0.25   # gap between bars in same group
INTER_GROUP_GAP = 1.0    # gap between groups


def apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    if ENABLE_STEPS_FILTER:
        df = df[df["steps"].isin(STEPS_FILTER)].copy()
        if df.empty:
            raise ValueError(f"No rows after steps filtering. steps={STEPS_FILTER}")

    if ENABLE_INPUT_LENGTHS_FILTER:
        df = df[df["input_length"].isin(INPUT_LENGTHS_FILTER)].copy()
        if df.empty:
            raise ValueError(f"No rows after input lengths filtering. input_lengths={INPUT_LENGTHS_FILTER}")

    if ENABLE_OUTPUT_LENGTHS_FILTER:
        df = df[df["gen_length"].isin(OUTPUT_LENGTHS_FILTER)].copy()
        if df.empty:
            raise ValueError(f"No rows after output lengths filtering. output_lengths={OUTPUT_LENGTHS_FILTER}")

    if ENABLE_BATCH_SIZES_FILTER:
        df = df[df["batch_size"].isin(BATCH_SIZES_FILTER)].copy()
        if df.empty:
            raise ValueError(f"No rows after batch sizes filtering. batch_sizes={BATCH_SIZES_FILTER}")

    return df


def main():
    if not os.path.exists(EXCEL_PATH):
        raise FileNotFoundError(f"Excel not found: {EXCEL_PATH}")

    df = pd.read_excel(EXCEL_PATH, sheet_name=SHEET_NAME)

    required = STACK_COLS + ["batch_size", "input_length", "steps", "block_length", "gen_length"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {SHEET_NAME}: {missing}")

    df = apply_filters(df)

    # Ensure numeric for stacking
    for c in STACK_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Define group keys
    group_cols = ["batch_size"]
    if GROUP_BY_INPUT_LENGTH:
        group_cols.append("input_length")

    # Sort so grouping is stable and bars are in a consistent order
    df = df.sort_values(group_cols + ["gen_length", "block_length"]).reset_index(drop=True)

    # ---- Build x positions:
    # For each group, we place bars for each (gen_length) inside that group.
    # If there are multiple rows per (group, gen_length) due to block_length etc,
    # we will keep each row as its own bar (one bar per configuration).
    x_positions = []
    x_tick_labels = []    # per-bar tick label (we'll use gen_length only)
    bar_rows = []         # row indices in plotting order

    group_centers = []    # for group label placement
    group_labels = []     # e.g. "b=1\nin=128"
    group_boundaries = [] # x position where group separator should be drawn

    cur_x = 0.0

    # Iterate groups in order
    for gkey, gdf in df.groupby(group_cols, sort=False):
        gdf = gdf.copy()

        # Keep order within group (by gen_length then block_length)
        gdf = gdf.sort_values(["gen_length", "block_length"]).reset_index(drop=True)

        start_x = cur_x

        for _, r in gdf.iterrows():
            x_positions.append(cur_x)
            # Only show output length as tick text (numbers only)
            x_tick_labels.append(str(int(r["gen_length"])))
            bar_rows.append(r)

            cur_x += (BAR_WIDTH + INTRA_GROUP_GAP)

        end_x = cur_x - (BAR_WIDTH + INTRA_GROUP_GAP)
        center_x = (start_x + end_x) / 2.0 if end_x >= start_x else start_x

        # Build group label shown once
        if GROUP_BY_INPUT_LENGTH:
            bsz, inlen = gkey
            glabel = f"b={int(bsz)}\nin={int(inlen)}"
        else:
            (bsz,) = gkey if isinstance(gkey, tuple) else (gkey,)
            glabel = f"b={int(bsz)}"

        group_centers.append(center_x)
        group_labels.append(glabel)

        # Mark boundary after group
        group_boundaries.append(cur_x - (BAR_WIDTH + INTRA_GROUP_GAP) / 2.0)

        # Add inter-group gap
        cur_x += INTER_GROUP_GAP

    # Convert bar_rows (Series objects) into a DataFrame for easy column access
    plot_df = pd.DataFrame(bar_rows).reset_index(drop=True)

    # ---- Plot
    plt.figure(figsize=(max(12, len(x_positions) * 0.28), 6))

    bottom = None
    for col in STACK_COLS:
        vals = plot_df[col].values
        if bottom is None:
            plt.bar(x_positions, vals, width=BAR_WIDTH, label=col)
            bottom = vals
        else:
            plt.bar(x_positions, vals, width=BAR_WIDTH, bottom=bottom, label=col)
            bottom = bottom + vals

    # Bar-level ticks: show only output length number
    plt.xticks(x_positions, x_tick_labels, rotation=0, ha="center")
    plt.ylabel("Time (ms)")

    steps_str = ",".join(str(s) for s in STEPS_FILTER) if ENABLE_STEPS_FILTER else "ALL"
    plt.title(f"LLaDA kernel breakdown (steps={steps_str})")

    # ---- Draw group separators (vertical dashed lines)
    # Skip the last boundary (end of all groups)
    for xb in group_boundaries[:-1]:
        plt.axvline(xb, linestyle="--", linewidth=1)

    # ---- Add group labels centered under groups (one label per group)
    # Place them slightly below x-axis ticks using axis transform.
    ax = plt.gca()
    for cx, glabel in zip(group_centers, group_labels):
        ax.text(
            cx, -0.05, glabel,
            ha="center", va="top",
            transform=ax.get_xaxis_transform()
        )

    # ---- Add left-side helper text (“batch size / input length / output length”)
    # helper = "batch size"
    # if GROUP_BY_INPUT_LENGTH:
    #     helper += "\ninput length"
    # helper += "\noutput length"
    # ax.text(
    #     -0.07, -0.18, helper,
    #     ha="right", va="top",
    #     transform=ax.transAxes
    # )

    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=200)
    print(f"Saved plot: {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
