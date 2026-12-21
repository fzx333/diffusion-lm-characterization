#!/bin/bash
#SBATCH --job-name=sdar_tp1_profile
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100_94gb"
#SBATCH --mem=300G
#SBATCH --cpus-per-task=8
#SBATCH -n 1
#SBATCH -t 18:00:00
#SBATCH -p gpu
#SBATCH --mail-type=begin,end
#SBATCH --mail-user=<you@example.edu>
#SBATCH --output=slurm_logs/slurm-tp1-%j.out
# #SBATCH --reservation=<your-cluster-reservation>

# NOTE: #SBATCH directives above (constraint/partition names, mail-user,
# reservation) are specific to the university HPC cluster used for the
# paper; adapt them to your own environment.

mkdir -p slurm_logs
set -euo pipefail

# Pull in HF_HOME and PATH (~/.local/bin, for pip --user installed
# accelerate/etc.) from your interactive shell config. If your .bashrc has
# an early `[[ $- != *i* ]] && return` guard, this won't take effect for a
# non-interactive Slurm shell -- check the echo below in the job log, and
# if HF_HOME prints empty, replace this line with the two `export`s directly.
source ~/.bashrc

module load cuda

conda activate diffusion_model

mkdir -p "${HF_HOME:?HF_HOME not set — check .bashrc sourcing above}"

# Reduce CUDA allocator fragmentation when swapping between the bl4 and bl32
# checkpoints within the same process (each is ~57GB on a 93GB H100).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# SDAR-30B-A3B-Chat is released as separate checkpoints per training block
# size; point these at your own local download locations (see JetEngine/README.md).
MODEL_MAP="4=/path/to/SDAR-30B-A3B-Chat,64=/path/to/SDAR-30B-A3B-Chat-b64"
SEQ_LENS="256,1024,4096"
BLOCK_LENGTHS="4,64"
BATCH_SIZE=8
OUT_DIR="./results"

echo "HF_HOME=$HF_HOME"
echo "Allocated GPU (Slurm view): $CUDA_VISIBLE_DEVICES"
echo "Node: $(hostname)"

# --- TP=1 control (single H100) ---
accelerate launch --multi_gpu profile_sdar.py \
    --tp 1 \
    --model_map "${MODEL_MAP}" \
    --seq_lens "${SEQ_LENS}" \
    --block_lengths "${BLOCK_LENGTHS}" \
    --batch_size "${BATCH_SIZE}" \
    --dump_kernel_breakdown \
    --no-enforce_eager \
    --out_dir "${OUT_DIR}"

echo "Done. CSV in ${OUT_DIR}/:"
ls -la "${OUT_DIR}"/*tp1*
# python3 plot_breakdown.py --results_dir "${OUT_DIR}"
