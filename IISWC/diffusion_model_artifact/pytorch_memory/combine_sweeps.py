"""Combine the five sequence-sweep CSVs into one.

All five input files share the same columns, so we just concatenate them.
Per-file renames are applied at load time so that llada2_seq_sweep and
llada2_analytical_seq_sweep end up as distinct model groups.
"""

from pathlib import Path
import pandas as pd

INPUT_DIR = Path("./b1")
OUTPUT_PATH = Path("./b1/combined_seq_sweep.csv")

# (filename, {old_model_name: new_model_name}) — empty dict means no rename.
INPUT_FILES: list[tuple[str, dict[str, str]]] = [
    ("llama3_seq_sweep.csv",             {}),
    ("dream_seq_sweep.csv",              {}),
    ("llada_seq_sweep.csv",              {}),
    ("llada2_seq_sweep.csv",             {"llada2": "llada2.1-mini"}),
    ("llada2_analytical_seq_sweep.csv",  {"llada2.1-mini": "llada2.1-mini-analytical"}),
]


def main() -> None:
    frames = []
    for name, renames in INPUT_FILES:
        path = INPUT_DIR / name
        df = pd.read_csv(path)
        if renames:
            df["model"] = df["model"].replace(renames)
        frames.append(df)
        print(f"Loaded {name}: {len(df)} rows")

    combined = pd.concat(frames, ignore_index=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_PATH, index=False)

    print(f"\nWrote {len(combined)} rows to {OUTPUT_PATH}")
    print("Rows per model:")
    print(combined["model"].value_counts().to_string())


if __name__ == "__main__":
    main()