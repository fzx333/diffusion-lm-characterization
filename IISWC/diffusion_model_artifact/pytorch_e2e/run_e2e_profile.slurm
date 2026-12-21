#!/bin/bash
#SBATCH --job-name=E2E_profile
#SBATCH --gres=gpu:1
#SBATCH --constraint="h100_94gb"
#SBATCH --mem=300G
#SBATCH -n 1
#SBATCH -t 48:00:00
#SBATCH -p gpu
#SBATCH --mail-type=begin,end
#SBATCH --mail-user=<you@example.edu>
#SBATCH --output=slurm_logs/slurm-%j.out
# #SBATCH --reservation=<your-cluster-reservation>

# NOTE: #SBATCH directives above (constraint/partition names, mail-user,
# reservation) are specific to the university HPC cluster used for the
# paper; adapt them (or drop SLURM entirely and invoke the python commands
# below directly on any machine with an H100 94GB-class GPU).

mkdir -p slurm_logs
mkdir -p profile_out
# mkdir -p "$HF_HOME"
# Other GPU options: --constraint="h100_94gb", --constraint="a100_80gb", --constraint="a100_40gb", --constraint="a40"

# Activate the conda env described in ../environment.yml, e.g.:
#   conda activate diffusion_model
PYTHON=python

# # AR baseline, all batch sizes
# $PYTHON benchmark.py --model llama3-8b --sweep batch \
#     --batch-sizes 1,2,4,8,16,32 --in-len 512 --out-len 512 \
#     --out-dir profile_out

# # LLaDA-8B, same scan
# $PYTHON benchmark.py --model llada-8b --sweep batch \
#     --batch-sizes 1,2,4,8,16,32 --in-len 512 --out-len 512 \
#     --out-dir profile_out

# # LLaDA-8B, same scan
# $PYTHON benchmark.py --model llada-8b --sweep batch \
#     --batch-sizes 1 --in-len 512 --out-len 512 \
#     --out-csv llada-8b_block1.csv \
#     --block-size 1

# $PYTHON benchmark.py --model llada-8b --sweep batch \
#     --batch-sizes 1 --in-len 512 --out-len 512 \
#     --out-csv llada-8b_block4.csv \
#     --block-size 4

# $PYTHON benchmark.py --model llada-8b --sweep batch \
#     --batch-sizes 1 --in-len 512 --out-len 512 \
#     --out-csv llada-8b_block16.csv \
#     --block-size 16

# $PYTHON benchmark.py --model llada-8b --sweep batch \
#     --batch-sizes 1 --in-len 512 --out-len 512 \
#     --out-csv llada-8b_block64.csv \
#     --block-size 64

# $PYTHON benchmark.py --model llada-8b --sweep batch \
#     --batch-sizes 1 --in-len 512 --out-len 512 \
#     --out-csv llada-8b_block256.csv \
#     --block-size 256

# # Dream-7B
# $PYTHON benchmark.py --model dream-7b --sweep batch \
#     --batch-sizes 1,2,4,8,16,32 --in-len 512 --out-len 512 \
#     --out-dir profile_out

# LLaDA-2.1-mini
$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block1.csv \
    --block-size 1

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block2.csv \
    --block-size 2

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block4.csv \
    --block-size 4

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block8.csv \
    --block-size 8

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block16.csv \
    --block-size 16

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block32.csv \
    --block-size 32

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block64.csv \
    --block-size 64

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block128.csv \
    --block-size 128

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block256.csv \
    --block-size 256

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 1024 --out-len 1024 \
    --out-csv llada2.1-mini_batch_1_block512.csv \
    --block-size 512

$PYTHON benchmark.py --model llada2.1-mini --sweep batch \
    --batch-sizes 1 --in-len 512 --out-len 512 \
    --out-csv llada2.1-mini_batch_1_block1024.csv \
    --block-size 1024


# # AR baseline
# python benchmark.py --model llama3-8b --sweep seqlen \
#     --batch-size 1 --io-pairs "32,32;64,64;128,128;256,256;512,512;1024,1024;2048,2048"
#     --out-dir profile_out

# # LLaDA-8B
# python benchmark.py --model llada-8b --sweep seqlen \
#     --batch-size 1 --io-pairs "32,32;64,64;128,128;256,256;512,512;1024,1024;2048,2048"
#     --out-dir profile_out

# # Sequence-length scan for Dream-7B
# python benchmark.py --model dream-7b --sweep seqlen \
#     --batch-size 1 --io-pairs "32,32;64,64;128,128;256,256;512,512;1024,1024"
#     --out-dir profile_out

# # LLaDA-2.1-mini sequence-length scan (steps unused; threshold-based)
# python benchmark.py --model llada2.1-mini --sweep seqlen \
#     --batch-size 1 --io-pairs "32,32;64,64;128,128;256,256;512,512;1024,1024;2048,2048"
#     --out-dir profile_out