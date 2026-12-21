"""Combine the four per-step memory-trace CSVs into one.

Same pattern as combine_sweeps.py: concatenate, rename `llada2` → `llada2.1-mini`.
"""

from pathlib import Path
import pandas as pd

INPUT_DIR = Path("./b1")
OUTPUT_PATH = Path("./b1/combined_step_trace.csv")

INPUT_FILES = [
    "llama3_step_trace.csv",
    "dream_step_trace.csv",
    "llada_step_trace.csv",
    "llada2_step_trace.csv",
]

MODEL_RENAMES = {
    "llada2": "llada2.1-mini",
}


def main() -> None:
    frames = []
    for name in INPUT_FILES:
        path = INPUT_DIR / name
        df = pd.read_csv(path)
        frames.append(df)
        print(f"Loaded {name}: {len(df)} rows")

    combined = pd.concat(frames, ignore_index=True)
    combined["model"] = combined["model"].replace(MODEL_RENAMES)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)

    print(f"\nWrote {len(combined)} rows to {OUTPUT_PATH}")
    print("Rows per model:")
    print(combined["model"].value_counts().to_string())


if __name__ == "__main__":
    main()