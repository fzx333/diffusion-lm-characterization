#!/bin/bash
#SBATCH --job-name=nsight_process
#SBATCH --mem=100G
#SBATCH -n 1
#SBATCH -t 18:00:00
#SBATCH -p cpu
#SBATCH --output=slurm_logs/slurm-%j.out

mkdir -p slurm_logs

# NOTE: paths below are specific to the university HPC cluster used for the
# paper (module-style NCU path, scratch storage under /bigtemp). Adapt: NCU
# should just be `ncu` if on your PATH; BASE can point anywhere with enough
# scratch space for raw .ncu-rep/.csv exports (these get large).

NCU=${NCU_BIN:-ncu}
# Activate the conda env described in ../environment.yml, e.g.:
#   conda activate diffusion_model
PYTHON=python

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
BASE=${NCU_SCRATCH_DIR:-./ncu_scratch}
REPORTS_DIR=$BASE/roofline_memory_reports
SECTIONS_DIR=${NCU_SECTIONS_DIR:-$BASE/roofline_memory_csv/sections}
RAW_DIR=$BASE/roofline_memory_csv/raw
SUMMARY_DIR=$BASE/roofline_memory_summary
ROOFLINE_AGG_DIR=$REPO_ROOT/nsight_profiling/results/roofline_aggregated
MEMORY_AGG_DIR=$REPO_ROOT/nsight_profiling/results/memory_aggregated

mkdir -p "$SECTIONS_DIR" "$RAW_DIR" "$SUMMARY_DIR" "$ROOFLINE_AGG_DIR" "$MEMORY_AGG_DIR"

# (1) Export sections CSV from each .ncu-rep
for f in "$REPORTS_DIR"/*.ncu-rep; do
    base=$(basename "${f%.ncu-rep}")
    out="$SECTIONS_DIR/${base}_sections.csv"
    if [ -f "$out" ]; then
        echo "[skip] sections already exists: $base"
        continue
    fi
    echo "[1/2] Exporting sections: $base"
    $NCU --import "$f" --csv > "$out"
done

# (2) Export raw CSV from each .ncu-rep
for f in "$REPORTS_DIR"/*.ncu-rep; do
    base=$(basename "${f%.ncu-rep}")
    out="$RAW_DIR/${base}_raw.csv"
    if [ -f "$out" ]; then
        echo "[skip] raw already exists: $base"
        continue
    fi
    echo "[2/2] Exporting raw:      $base"
    $NCU --import "$f" --page raw --csv > "$out"
done

# (3) Summarize the sections export
$PYTHON post_processing_scripts/summarize_ncu.py "$SECTIONS_DIR"/*_sections.csv -o "$SUMMARY_DIR"

# (4) Summarize the raw export
$PYTHON post_processing_scripts/parse_raw_ncu.py "$RAW_DIR"/*_raw.csv -o "$SUMMARY_DIR"

# (5) Merge the sections and raw exports
$PYTHON post_processing_scripts/merge_ncu.py -d "$SUMMARY_DIR"/ -o "$SUMMARY_DIR"

# (6) Split and aggregate the combined summary
$PYTHON post_processing_scripts/split_aggregate_ncu.py "$SUMMARY_DIR"/*_combined_summary.csv --roofline-dir "$ROOFLINE_AGG_DIR" --memory-dir "$MEMORY_AGG_DIR"
