"""
Merge a sections-export summary (from summarize_ncu.py) with a raw-export
summary (from parse_raw_ncu.py) into a single combined per-kernel-invocation
CSV.

The two inputs come from the same .ncu-rep file, exported two ways:
    ncu --import report.ncu-rep --csv          > sections.csv
    ncu --import report.ncu-rep --page raw --csv > raw.csv

They have identical (ID, Kernel Name) pairs but different metric coverage:
    sections: curated metrics with advisor-friendly names (e.g. SOL::Duration)
    raw:      absolute FLOP counts, absolute DRAM bytes, full metric catalog

Two usage modes:

  Pair mode (explicit):
    python merge_ncu.py SECTIONS.csv RAW.csv [-o OUT_DIR]

  Batch mode (discovery):
    python merge_ncu.py -d INPUT_DIR [-o OUT_DIR]

In batch mode, the script scans INPUT_DIR for all '*_summary.csv' (sections)
and '*_raw_summary.csv' (raw) files and pairs them by common prefix.

Two sections-naming conventions are recognized:
    <prefix>_sections_summary.csv   (explicit)
    <prefix>_summary.csv            (plain; used when the explicit form is absent)
Raw files always match <prefix>_raw_summary.csv.

For example, in a directory containing:
    dream_sections_summary.csv, dream_raw_summary.csv,
    llada_sections_summary.csv, llada_raw_summary.csv
it produces two merged outputs:
    dream_combined_summary.csv
    llada_combined_summary.csv
Unmatched files (sections without a raw partner, or vice versa) are listed
as warnings and skipped.

Merge strategy (per pair):
    1. Join on ID (inner join, with a warning if either side has extras).
    2. Sanity-check Kernel Name matches between the two sides. Allow superficial
       namespace differences (e.g. "at::" vs "native::") by comparing a
       normalized form.
    3. Keep all columns from both sides -- do NOT dedupe overlap columns
       automatically. The user can drop columns downstream in the split step.
       Overlap columns (e.g. Duration appears in both as SOL::Duration [s]
       and gpu__time_duration.sum [s]) are informative: if they disagree that
       indicates a real problem worth investigating.
    4. Drop the duplicate "Kernel Name" from the raw side (keep only sections').
    5. Column order: identity first (ID, Kernel Name), then all sections
       columns, then all raw columns.

Output:
    <stem>_combined_summary.csv
    <stem>_combined_metadata.txt

Stem derivation: common prefix of the two input stems, with "_summary" and
"_raw_summary" suffixes stripped. E.g.:
    dream_profile_summary.csv + dream_profile_raw_summary.csv
    -> dream_profile_combined_summary.csv
"""

import argparse
import os
import re
import sys
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Kernel name normalization for the sanity check.
# ---------------------------------------------------------------------------

# Strip leading "void ", template args, namespace qualifiers -- enough to
# compare two kernel names that differ only in superficial ways.
_WS = re.compile(r"\s+")

def normalize_kernel_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.strip()
    # Replace different namespace qualifiers that commonly vary
    # (old PyTorch used at::, newer uses native::).
    s = s.replace("native::", "")
    s = s.replace("at::", "")
    # Collapse whitespace.
    s = _WS.sub(" ", s)
    return s


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def common_stem(a: str, b: str) -> str:
    """Return the longest common prefix of two strings, trimmed of trailing
    underscores and suffixes like '_summary', '_raw_summary'."""
    # Strip known suffixes
    for suf in ("_raw_summary", "_summary"):
        if a.endswith(suf):
            a = a[: -len(suf)]
        if b.endswith(suf):
            b = b[: -len(suf)]
    # Longest common prefix
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    stem = a[:i].rstrip("_-.")
    return stem or "combined"


def merge(sections_path: Path, raw_path: Path, out_dir: Path):
    print(f"[1/4] Loading inputs ...", file=sys.stderr)
    sec = pd.read_csv(sections_path)
    raw = pd.read_csv(raw_path)

    if "ID" not in sec.columns or "Kernel Name" not in sec.columns:
        print(f"ERROR: sections file missing 'ID' or 'Kernel Name': {sections_path}",
              file=sys.stderr)
        sys.exit(2)
    if "ID" not in raw.columns or "Kernel Name" not in raw.columns:
        print(f"ERROR: raw file missing 'ID' or 'Kernel Name': {raw_path}",
              file=sys.stderr)
        sys.exit(2)

    # Guard: detect swapped arguments. Sections files have columns prefixed
    # with "SOL::", "MemWorkload::", "Launch::", "Occupancy::". Raw files
    # have columns like "sm__*", "dram__*", "lts__*", "gpu__*".
    sec_looks_like_sections = any(
        c.startswith(("SOL::", "MemWorkload::", "Launch::", "Occupancy::"))
        for c in sec.columns
    )
    raw_looks_like_raw = any(
        c.startswith(("sm__", "dram__", "lts__", "gpu__", "l1tex__"))
        for c in raw.columns
    )
    if not sec_looks_like_sections:
        print(f"ERROR: first argument ({sections_path.name}) doesn't look like a\n"
              f"sections-summary CSV (no 'SOL::' / 'MemWorkload::' columns).\n"
              f"Did you swap the arguments? Usage: merge_ncu.py SECTIONS RAW",
              file=sys.stderr)
        sys.exit(2)
    if not raw_looks_like_raw:
        print(f"ERROR: second argument ({raw_path.name}) doesn't look like a\n"
              f"raw-summary CSV (no 'sm__' / 'dram__' columns).\n"
              f"Did you swap the arguments? Usage: merge_ncu.py SECTIONS RAW",
              file=sys.stderr)
        sys.exit(2)

    sec_ids = set(sec["ID"].astype(int))
    raw_ids = set(raw["ID"].astype(int))

    only_sec = sec_ids - raw_ids
    only_raw = raw_ids - sec_ids
    common = sec_ids & raw_ids

    print(f"  sections: {len(sec_ids)} unique IDs", file=sys.stderr)
    print(f"  raw:      {len(raw_ids)} unique IDs", file=sys.stderr)
    print(f"  matching: {len(common)} IDs", file=sys.stderr)
    if only_sec:
        print(f"  WARNING: {len(only_sec)} IDs only in sections (first few: "
              f"{sorted(only_sec)[:5]})", file=sys.stderr)
    if only_raw:
        print(f"  WARNING: {len(only_raw)} IDs only in raw (first few: "
              f"{sorted(only_raw)[:5]})", file=sys.stderr)

    # --- Sanity check: kernel names should match per ID --------------------
    print(f"[2/4] Verifying kernel name consistency ...", file=sys.stderr)
    sec_names = sec.set_index("ID")["Kernel Name"]
    raw_names = raw.set_index("ID")["Kernel Name"]
    mismatches = []
    namespace_diffs = 0
    for kid in sorted(common):
        sn = sec_names.loc[kid]
        rn = raw_names.loc[kid]
        # If multiple rows per ID (shouldn't happen but guard), take first.
        if isinstance(sn, pd.Series): sn = sn.iloc[0]
        if isinstance(rn, pd.Series): rn = rn.iloc[0]
        if sn == rn:
            continue
        if normalize_kernel_name(sn) == normalize_kernel_name(rn):
            namespace_diffs += 1
        else:
            mismatches.append((kid, sn, rn))

    if namespace_diffs:
        print(f"  NOTE: {namespace_diffs} IDs differ only in namespace "
              f"(at:: vs native::); this is cosmetic, merge will proceed.",
              file=sys.stderr)
    if mismatches:
        print(f"  ERROR: {len(mismatches)} IDs have fundamentally different "
              f"kernel names. First few:", file=sys.stderr)
        for kid, sn, rn in mismatches[:3]:
            print(f"    ID={kid}:", file=sys.stderr)
            print(f"      sections: {sn[:80]}", file=sys.stderr)
            print(f"      raw:      {rn[:80]}", file=sys.stderr)
        print("  Refusing to merge -- these files probably don't come from "
              "the same .ncu-rep.", file=sys.stderr)
        sys.exit(2)

    # --- Merge -----------------------------------------------------------
    print(f"[3/4] Merging on ID ...", file=sys.stderr)
    # Drop the redundant Kernel Name from the raw side before joining, so we
    # don't get "Kernel Name_x" and "Kernel Name_y" suffixes.
    raw_for_merge = raw.drop(columns=["Kernel Name"])

    # Inner join on ID; that way rows with a mismatch (only one side has it)
    # are dropped with the warning already printed.
    merged = sec.merge(raw_for_merge, on="ID", how="inner", validate="one_to_one")

    # Put ID and Kernel Name first (they already are, but be explicit).
    lead = ["ID", "Kernel Name"]
    other = [c for c in merged.columns if c not in lead]
    merged = merged[lead + other]

    # --- Write outputs ---------------------------------------------------
    print(f"[4/4] Writing outputs ...", file=sys.stderr)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = common_stem(sections_path.stem, raw_path.stem)
    # Avoid "combined_combined_summary.csv" when fallback stem is used
    if stem == "combined":
        summary_path  = out_dir / f"{stem}_summary.csv"
        metadata_path = out_dir / f"{stem}_metadata.txt"
    else:
        summary_path  = out_dir / f"{stem}_combined_summary.csv"
        metadata_path = out_dir / f"{stem}_combined_metadata.txt"

    merged.to_csv(summary_path, index=False)

    # Identify columns that appear to overlap conceptually, so the user
    # knows which pairs to cross-check or dedupe in the split step.
    overlap_notes = _overlap_notes(merged.columns)

    with open(metadata_path, "w") as f:
        f.write(f"# NSight Compute combined (sections + raw) summary\n")
        f.write(f"# Sections source: {sections_path.name}\n")
        f.write(f"# Raw source:      {raw_path.name}\n")
        f.write(f"# Kernel invocations: {len(merged)}\n")
        f.write(f"# Columns: {len(merged.columns)}\n")
        f.write(f"#   sections columns: {len(sec.columns)}\n")
        f.write(f"#   raw columns:      {len(raw_for_merge.columns)}\n")
        if only_sec:
            f.write(f"\n## IDs only in sections ({len(only_sec)}): "
                    f"{sorted(only_sec)[:20]}{' ...' if len(only_sec) > 20 else ''}\n")
        if only_raw:
            f.write(f"\n## IDs only in raw ({len(only_raw)}): "
                    f"{sorted(only_raw)[:20]}{' ...' if len(only_raw) > 20 else ''}\n")
        if namespace_diffs:
            f.write(f"\n## Kernel name normalization\n")
            f.write(f"{namespace_diffs} IDs had names differing only in namespace "
                    f"(e.g. 'at::' vs 'native::'). This is cosmetic -- the merge "
                    f"keeps the sections-side name.\n")
        if overlap_notes:
            f.write(f"\n## Conceptual overlap between sections and raw columns\n")
            f.write(f"(These are the same underlying metric exported two ways.\n")
            f.write(f"Values should agree; use either one downstream.)\n\n")
            for concept, sec_col, raw_col in overlap_notes:
                f.write(f"  {concept}\n")
                f.write(f"    sections: {sec_col}\n")
                f.write(f"    raw:      {raw_col}\n")

    print(f"  -> {summary_path}", file=sys.stderr)
    print(f"  -> {metadata_path}", file=sys.stderr)
    print(f"  merged: {len(merged)} rows x {len(merged.columns)} cols",
          file=sys.stderr)

    return summary_path, metadata_path


def _overlap_notes(cols):
    """Identify sections <-> raw column pairs that describe the same thing."""
    pairs = [
        ("duration",            "SOL::Duration [s]",                    "gpu__time_duration.sum [s]"),
        ("compute SM throughput %", "SOL::Compute (SM) Throughput [%]", "sm__throughput.avg.pct_of_peak_sustained_elapsed [%]"),
        ("memory throughput %",   "SOL::Memory Throughput [%]",          "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed [%]"),
        ("DRAM throughput %",     "SOL::DRAM Throughput [%]",            "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed [%]"),
        ("L1/TEX cache throughput %", "SOL::L1/TEX Cache Throughput [%]","l1tex__throughput.avg.pct_of_peak_sustained_active [%]"),
        ("L2 cache throughput %", "SOL::L2 Cache Throughput [%]",        "lts__throughput.avg.pct_of_peak_sustained_elapsed [%]"),
        ("L1/TEX hit rate %",     "MemWorkload::L1/TEX Hit Rate [%]",    "l1tex__t_sector_hit_rate.pct [%]"),
        ("L2 hit rate %",         "MemWorkload::L2 Hit Rate [%]",        "lts__t_sector_hit_rate.pct [%]"),
        ("DRAM frequency",        "SOL::DRAM Frequency [Hz]",            "dram__cycles_elapsed.avg.per_second"),
        ("SM frequency",          "SOL::SM Frequency [Hz]",              "sm__cycles_elapsed.avg.per_second"),
        ("memory bandwidth",      "MemWorkload::Memory Throughput [byte/s]", "dram__bytes.sum.per_second"),
    ]
    return [(c, s, r) for c, s, r in pairs if s in cols and r in cols]


def discover_pairs(input_dir: Path):
    """
    Scan input_dir for sections summaries and raw summaries, pair them by
    common prefix.

    Recognizes two naming conventions for sections files:
      <prefix>_sections_summary.csv   (explicit form, e.g. if the ncu export
                                       was named foo_sections.csv and passed
                                       to summarize_ncu.py)
      <prefix>_summary.csv            (plain form, if the ncu export was just
                                       named foo.csv)
    Raw files always end in <prefix>_raw_summary.csv.

    Returns (pairs, orphans_sections, orphans_raw) where pairs is a list of
    (prefix, sections_path, raw_path) tuples.
    """
    if not input_dir.is_dir():
        print(f"ERROR: not a directory: {input_dir}", file=sys.stderr)
        sys.exit(2)

    # All _summary.csv files in the directory (no recursion).
    all_summaries = sorted(input_dir.glob("*_summary.csv"))

    # Split by suffix. Order of checks matters: longer/more-specific suffixes
    # must be tested first, because "_sections_summary.csv" and
    # "_raw_summary.csv" both also end in "_summary.csv".
    sections = {}  # prefix -> path
    raws = {}      # prefix -> path
    for p in all_summaries:
        name = p.name
        if name.endswith("_sections_summary.csv"):
            prefix = name[: -len("_sections_summary.csv")]
            sections[prefix] = p
        elif name.endswith("_raw_summary.csv"):
            prefix = name[: -len("_raw_summary.csv")]
            raws[prefix] = p
        elif name.endswith("_summary.csv"):
            prefix = name[: -len("_summary.csv")]
            # Only record as sections if not already registered under that
            # prefix (the explicit _sections_summary form wins).
            sections.setdefault(prefix, p)
        # else: not a recognized summary file, ignore silently

    common_prefixes = sorted(set(sections.keys()) & set(raws.keys()))
    pairs = [(pfx, sections[pfx], raws[pfx]) for pfx in common_prefixes]

    orphan_sections = [(pfx, sections[pfx]) for pfx in sorted(sections)
                       if pfx not in raws]
    orphan_raws = [(pfx, raws[pfx]) for pfx in sorted(raws)
                   if pfx not in sections]

    return pairs, orphan_sections, orphan_raws


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Two modes: explicit pair (positional) OR directory-scan (-d).
    ap.add_argument("sections", type=Path, nargs="?",
                    help="sections summary CSV from summarize_ncu.py "
                         "(omit when using -d)")
    ap.add_argument("raw", type=Path, nargs="?",
                    help="raw summary CSV from parse_raw_ncu.py "
                         "(omit when using -d)")
    ap.add_argument("-d", "--dir", type=Path, default=None,
                    help="Batch mode: scan this directory for all "
                         "*_summary.csv / *_raw_summary.csv pairs and merge "
                         "each matched pair. Pairing is by common prefix; "
                         "sections files may end in either _sections_summary.csv "
                         "or _summary.csv, raw files must end in _raw_summary.csv.")
    ap.add_argument("-o", "--out-dir", type=Path, default=None,
                    help="Output directory (default: current dir in pair "
                         "mode; same as --dir in batch mode)")
    args = ap.parse_args()

    # -------- Batch mode --------
    if args.dir is not None:
        if args.sections is not None or args.raw is not None:
            print("ERROR: -d is mutually exclusive with positional args.",
                  file=sys.stderr)
            sys.exit(2)

        out_dir = args.out_dir if args.out_dir is not None else args.dir
        pairs, orphan_sec, orphan_raw = discover_pairs(args.dir)

        if orphan_sec:
            print(f"WARNING: {len(orphan_sec)} sections file(s) have no matching "
                  f"raw partner (will be skipped):", file=sys.stderr)
            for pfx, p in orphan_sec:
                print(f"  {p.name}  (looked for {pfx}_raw_summary.csv)",
                      file=sys.stderr)
        if orphan_raw:
            print(f"WARNING: {len(orphan_raw)} raw file(s) have no matching "
                  f"sections partner (will be skipped):", file=sys.stderr)
            for pfx, p in orphan_raw:
                print(f"  {p.name}  (looked for {pfx}_summary.csv)",
                      file=sys.stderr)

        if not pairs:
            print(f"ERROR: no matched pairs found in {args.dir}",
                  file=sys.stderr)
            sys.exit(2)

        print(f"Found {len(pairs)} matched pair(s) in {args.dir}:",
              file=sys.stderr)
        for pfx, sp, rp in pairs:
            print(f"  {pfx}: {sp.name}  +  {rp.name}", file=sys.stderr)
        print(file=sys.stderr)

        for i, (pfx, sp, rp) in enumerate(pairs, 1):
            print(f"=== [{i}/{len(pairs)}] Merging {pfx} ===", file=sys.stderr)
            merge(sp, rp, out_dir)
            print(file=sys.stderr)

        return

    # -------- Pair mode (existing behavior) --------
    if args.sections is None or args.raw is None:
        ap.error("either provide SECTIONS and RAW positional args, or use -d")

    for p in (args.sections, args.raw):
        if not p.exists():
            print(f"ERROR: file not found: {p}", file=sys.stderr)
            sys.exit(1)

    out_dir = args.out_dir if args.out_dir is not None else Path(".")
    merge(args.sections, args.raw, out_dir)


if __name__ == "__main__":
    main()