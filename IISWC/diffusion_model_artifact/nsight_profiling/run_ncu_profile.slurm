#!/bin/bash
#SBATCH --job-name=nsight_profile
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100_94gb"
#SBATCH --mem=300G
#SBATCH -n 1
#SBATCH -t 18:00:00
#SBATCH -p gpu
#SBATCH --mail-type=begin,end
#SBATCH --mail-user=<you@example.edu>
#SBATCH --output=slurm_logs/slurm-%j.out
# #SBATCH --reservation=<your-cluster-reservation>

# NOTE: #SBATCH directives above (constraint/partition names, mail-user,
# reservation), the `module load`-style NCU path below, and BASE (scratch
# storage) are all specific to the university HPC cluster used for the
# paper. Adapt them: BASE can point anywhere with enough scratch space for
# raw .ncu-rep reports (these get large -- see README), and NCU should just
# be `ncu` if Nsight Compute is on your PATH.

mkdir -p slurm_logs
# Other GPU options: --constraint="h100_94gb", --constraint="a100_80gb", --constraint="a100_40gb", --constraint="a40"

BASE=${NCU_SCRATCH_DIR:-./ncu_scratch}

# NCU needs a writable tmp dir for its lock file; /tmp may be unwritable or shared on this cluster.
export TMPDIR=$BASE/tmp
mkdir -p "$TMPDIR"

NCU=${NCU_BIN:-ncu}
# Activate the conda env described in ../environment.yml, e.g.:
#   conda activate diffusion_model
PYTHON=python
OUTDIR=$BASE/roofline_memory_reports
mkdir -p "$OUTDIR"

# Common NCU flags shared across all runs
NCU_FLAGS=(
  --profile-from-start off --replay-mode kernel
  --set roofline --section MemoryWorkloadAnalysis
  --section MemoryWorkloadAnalysis_Chart --section LaunchStats --section Occupancy
  --target-processes all
)

# ==============================================================================
# Sweep configuration — edit these arrays to control which combos get profiled.
# Every combination of values in each group will be run.
# ==============================================================================

# Shared: batch size, input length, output length
B_VALUES=(1)

# IN_VALUES=(32 64 128 256 512 1024 2048)
# SEQUENCE_LENGTHS=(2048)

IN_VALUES=(32)
SEQUENCE_LENGTHS=(32 64 128 256 512 1024 2048)
OUT_VALUES=()
for _seq in "${SEQUENCE_LENGTHS[@]}"; do
    OUT_VALUES+=($((_seq - 32)))
done

# IN_VALUES=(1024)
# OUT_VALUES=(1024)

# IN_VALUES=(128)
# OUT_VALUES=(2048)

# LLaDA: steps (--steps); block_length sweep
# LLADA_STEPS=(8)
# LLADA_BLOCKS=(1 4 16 64 256 1024)

# LLaDA 2.1-mini: block-length (--block-length)
LLADA21_BLOCKS=(64 256 1024)
# LLADA21_BLOCKS=(32)

# DREAM: steps (--steps)
DREAM_STEPS=(32)

# Llama3-8B: decode_step_idx (--decode_step_idx)
# LLAMA3_DECODE_STEPS=()

# ==============================================================================

# ------------------------------------------------------------------------------
# LLaDA
# ------------------------------------------------------------------------------
# for b in "${B_VALUES[@]}"; do
#   for in_len in "${IN_VALUES[@]}"; do
#     for out_len in "${OUT_VALUES[@]}"; do
#       for steps in "${LLADA_STEPS[@]}"; do
#         for block in "${LLADA_BLOCKS[@]}"; do
#           out=${OUTDIR}/llada_profile_b${b}_in${in_len}_out${out_len}_steps${steps}_block${block}_roofline_memory
#           if [ -f "${out}.ncu-rep" ]; then
#             echo "[skip] already exists: $(basename $out)"
#             continue
#           fi
#           echo "[profile] llada b=${b} in=${in_len} out=${out_len} steps=${steps} block=${block}"
#           $NCU "${NCU_FLAGS[@]}" \
#             -o ${out} \
#             $PYTHON llada_benchmark.py \
#             --batch_size ${b} --prompt_len ${in_len} --gen_length ${out_len} \
#             --steps ${steps} --block_length ${block} \
#             --forward_only --warmup 1
#         done
#       done
#     done
#   done
# done

# ------------------------------------------------------------------------------
# LLaMA3-8B — decode
# (--decode_step_idx kept fixed; sweep b/in/out)
# ------------------------------------------------------------------------------
# for b in "${B_VALUES[@]}"; do
#   for in_len in "${IN_VALUES[@]}"; do
#     for out_len in "${OUT_VALUES[@]}"; do
#       # decode_step_idx = out_len → KV cache = in_len + out_len = seq_len (full context)
#       decode_step=$(( out_len ))
#       out=${OUTDIR}/llama3_profile_b${b}_in${in_len}_out${out_len}_decode_step${decode_step}_roofline_memory
#       if [ -f "${out}.ncu-rep" ]; then
#         echo "[skip] already exists: $(basename $out)"
#         continue
#       fi
#       echo "[profile] llama3-decode b=${b} in=${in_len} out=${out_len} decode_step=${decode_step}"
#       $NCU "${NCU_FLAGS[@]}" \
#         -o ${out} \
#         $PYTHON llama3_8b_benchmark.py \
#         --mode decode --batch_size ${b} --input_len ${in_len} --output_len ${out_len} \
#         --dtype bf16 --decode_step_idx ${decode_step}
#     done
#   done
# done

# ------------------------------------------------------------------------------
# LLaMA3-8B — prefill
# ------------------------------------------------------------------------------
# for b in "${B_VALUES[@]}"; do
#   for in_len in "${IN_VALUES[@]}"; do
#     for out_len in "${OUT_VALUES[@]}"; do
#       out=${OUTDIR}/llama3_profile_b${b}_in${in_len}_out${out_len}_prefill_roofline_memory
#       if [ -f "${out}.ncu-rep" ]; then
#         echo "[skip] already exists: $(basename $out)"
#         continue
#       fi
#       echo "[profile] llama3-prefill b=${b} in=${in_len} out=${out_len}"
#       $NCU "${NCU_FLAGS[@]}" \
#         -o ${out} \
#         $PYTHON llama3_8b_benchmark.py \
#         --mode prefill --batch_size ${b} --input_len ${in_len} --output_len ${out_len} \
#         --dtype bf16
#     done
#   done
# done

# ------------------------------------------------------------------------------
# DREAM-7B
# ------------------------------------------------------------------------------
for b in "${B_VALUES[@]}"; do
  for in_len in "${IN_VALUES[@]}"; do
    for out_len in "${OUT_VALUES[@]}"; do
      for steps in "${DREAM_STEPS[@]}"; do
        out=${OUTDIR}/dream_profile_b${b}_in${in_len}_out${out_len}_steps${steps}_single_step_roofline_memory
        if [ -f "${out}.ncu-rep" ]; then
          echo "[skip] already exists: $(basename $out)"
          continue
        fi
        echo "[profile] dream b=${b} in=${in_len} out=${out_len} steps=${steps}"
        $NCU "${NCU_FLAGS[@]}" \
          -o ${out} \
          $PYTHON dream_benchmark.py \
          --profile_mode single_step --batch_size ${b} --input_len ${in_len} --output_len ${out_len} \
          --steps ${steps} \
          --warmup_runs 1 --temperature 0.8 --top_p 0.95
      done
    done
  done
done

# ------------------------------------------------------------------------------
# LLaDA 2.1-mini — first block WITHOUT KV-cache (target-block 0)
# seq_len seen by model = in_len + block (varies with block_size).
# Already collected; kept here for reference only.
# ------------------------------------------------------------------------------
# for b in "${B_VALUES[@]}"; do
#   for in_len in "${IN_VALUES[@]}"; do
#     for out_len in "${OUT_VALUES[@]}"; do
#       for block in "${LLADA21_BLOCKS[@]}"; do
#         last_block=$(( out_len / block - 1 ))
#         out=${OUTDIR}/llada21_mini_profile_b${b}_in${in_len}_out${out_len}_block${block}_single_step_roofline_memory
#         if [ -f "${out}.ncu-rep" ]; then
#           echo "[skip] already exists: $(basename $out)"
#           continue
#         fi
#         echo "[profile] llada21-mini b=${b} in=${in_len} out=${out_len} block=${block}"
#         $NCU "${NCU_FLAGS[@]}" --csv \
#           -o ${out} \
#           $PYTHON llada21_mini_benchmark.py \
#           --batch-size ${b} --input-len ${in_len} --output-len ${out_len} \
#           --block-length ${block} \
#           --profile-mode single-step --target-block ${last_block} --warmup 1
#       done
#     done
#   done
# done

# ------------------------------------------------------------------------------
# LLaDA 2.1-mini — last block WITH KV-cache
# KV-cache is used: M = block_length for every layer (attention projections,
# dense FFN, MoE experts).  Target the last block so the KV-cache holds the
# full context (in_len + out_len - block tokens), which is the steady-state
# worst case and most representative of actual inference cost.
# ------------------------------------------------------------------------------
# for b in "${B_VALUES[@]}"; do
#   for in_len in "${IN_VALUES[@]}"; do
#     for out_len in "${OUT_VALUES[@]}"; do
#       for block in "${LLADA21_BLOCKS[@]}"; do
#         last_block=$(( out_len / block - 1 ))
#         out=${OUTDIR}/llada21_mini_profile_b${b}_in${in_len}_out${out_len}_block${block}_kvcache_last_block_roofline_memory
#         if [ -f "${out}.ncu-rep" ]; then
#           echo "[skip] already exists: $(basename $out)"
#           continue
#         fi
#         echo "[profile] llada21-mini kvcache b=${b} in=${in_len} out=${out_len} block=${block} last_block=${last_block}"
#         $NCU "${NCU_FLAGS[@]}" --csv \
#           -o ${out} \
#           $PYTHON llada21_mini_benchmark.py \
#           --batch-size ${b} --input-len ${in_len} --output-len ${out_len} \
#           --block-length ${block} \
#           --profile-mode single-step --target-block ${last_block} --warmup 1
#       done
#     done
#   done
# done

# --set basic \
# --section SpeedOfLight_RooflineChart \
# --metrics dram__bytes.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,gpu__time_duration.sum \

# --section SpeedOfLight --section SpeedOfLight_RooflineChart --section MemoryWorkloadAnalysis \
# --section MemoryWorkloadAnalysis_Chart --section LaunchStats --section Occupancy \

# --set roofline --section MemoryWorkloadAnalysis \
# --section MemoryWorkloadAnalysis_Chart --section LaunchStats --section Occupancy \

# /sw/ubuntu2204/ebu082024/software/common/core/cuda/12.8.1/nsight-compute-2025.1.1/ncu --import roofline_profile_reports/llada_profile_b1_in64_out64_steps8_block64_roofline.ncu-rep --csv > roofline_profile_reports/llada_profile_b1_in64_out64_steps8_block64_roofline.csv

