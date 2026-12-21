#!/bin/bash
#SBATCH --job-name=Memory_profile
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100_94gb"
#SBATCH --mem=300G
#SBATCH -n 1
#SBATCH -t 18:00:00
#SBATCH -p gpu
#SBATCH --mail-type=begin,end
#SBATCH --mail-user=<you@example.edu>
#SBATCH --output=slurm_logs/slurm-%j.out

# NOTE: #SBATCH directives above (constraint/partition names, mail-user) are
# specific to the university HPC cluster used for the paper; adapt them (or
# drop SLURM entirely and invoke the python commands below directly on any
# machine with an H100 94GB-class GPU).

mkdir -p slurm_logs
mkdir -p "$HF_HOME"
# Other GPU options: --constraint="h100_94gb", --constraint="a100_80gb", --constraint="a100_40gb", --constraint="a40"

# Activate the conda env described in ../environment.yml, e.g.:
#   conda activate diffusion_model
PYTHON=python

# SEQUENCE_LENGTHS=(64 128 256 512 1024 2048 4096 8192)
# OUT_VALUES=()
# for _seq in "${SEQUENCE_LENGTHS[@]}"; do
#     OUT_VALUES+=($((_seq - 32)))
# done

# # AR baseline
# $PYTHON profile_memory.py --model llama3 \
#     --pairs 32,32 64,64 128,128 256,256 512,512 1024,1024 2048,2048 4096,4096 \
#     --trace-in 1024 --trace-out 1024 \
#     --batch-size 1

# # AR baseline
# $PYTHON profile_memory.py --model llama3 \
#     --trace-in 1024 --trace-out 1024 \
#     --batch-size 1 --trace-only

# LLaDA-8B (custom generate vendored in this script)
#   block_length defaults to out_len, steps defaults to out_len
# $PYTHON profile_memory.py --model llada \
#     --trace-in 1024 --trace-out 1024 \
#     --batch-size 1 --trace-only

# # Dream-7B (uses model.diffusion_generate)
# $PYTHON profile_memory.py --model dream \
#     --trace-in 1024 --trace-out 1024 \
#     --batch-size 1 --trace-only

# LLaDA2.1-mini (custom .generate from trust_remote_code)
#   block_length defaults to 32, steps defaults to out_len
# $PYTHON profile_memory.py --model llada2 \
#     --pairs 32,32 64,64 128,128 256,256 512,512 1024,1024 2048,2048 4096,4096 \
#     --trace-in 1024 --trace-out 1024 \
#     --batch-size 1

# LLaDA2.1-mini block-size sweep (in=128, out=2048, steps_per_block=1)
#   Each block gets exactly 1 denoising step (greedy), so block_size is the
#   only variable: KV ∝ num_completed_blocks, activation ∝ intra-block attn.
# $PYTHON profile_block_sweep.py \
#     --in-len 128 --out-len 2048 \
#     --block-sizes 1 4 16 64 256 1024 \
#     --steps-per-block 1 \
#     --batch-size 1

# python profile_memory_fastdllm.py --cache-mode prefix --pairs 32,32 64,64 128,128 256,256 512,512 1024,1024 2048,2048 4096,4096

# python profile_memory_fastdllm.py --cache-mode dual   --pairs 32,32 64,64 128,128 256,256 512,512 1024,1024 2048,2048 4096,4096

$PYTHON profile_memory_dllmcache.py --pairs 32,32 64,64 128,128 256,256 512,512 1024,1024 2048,2048 4096,4096 --batch-size 1
