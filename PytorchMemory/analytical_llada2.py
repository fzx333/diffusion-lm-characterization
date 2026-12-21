#!/usr/bin/env python3
"""
Analytical memory decomposition for LLaDA2.1-mini assuming an optimized
implementation with proper KV caching and flash attention.

With KV cache + flash attention:
  - weights    : fixed model parameters in bf16
  - kv_cache   : 2 × layers × kv_heads × head_dim × seq_len × bf16_bytes
  - activations: peak for one block forward pass (block_size tokens only),
                 dominated by the fp32 logits buffer; constant w.r.t. seq_len

Output format matches profile_out/llada2_seq_sweep.csv.
"""

import csv
import os

# ── LLaDA2.1-mini architecture (from config.json) ────────────────────────────
NUM_LAYERS           = 20
NUM_KV_HEADS         = 4
HEAD_DIM             = 128
HIDDEN_SIZE          = 2048
NUM_HEADS            = 16
VOCAB_SIZE           = 157_184
DENSE_INTERMEDIATE   = 5120   # layer 0 is dense (first_k_dense_replace=1)
MOE_INTERMEDIATE     = 512    # per-expert intermediate size
NUM_EXPERTS_PER_TOK  = 8      # routed experts activated per token
NUM_SHARED_EXPERTS   = 1      # always-on shared expert

BF16 = 2   # bytes
FP32 = 4   # bytes
GiB  = 1024 ** 3

# Measured weight footprint (bf16, all 20 layers + embeddings)
WEIGHTS_GB   = 30.27850580215454
WEIGHTS_BYTES = int(WEIGHTS_GB * GiB)

# Default block size for LLaDA2 generation
DEFAULT_BLOCK_SIZE = 32


def kv_bytes(seq_len: int) -> int:
    """Analytical KV cache for seq_len committed tokens."""
    return 2 * NUM_LAYERS * NUM_KV_HEADS * HEAD_DIM * seq_len * BF16


def activation_bytes(block_size: int = DEFAULT_BLOCK_SIZE, batch: int = 1) -> int:
    """
    Peak activation for one block forward pass with KV cache + flash attention.

    Flash attention never materialises the full seq_len × seq_len attention
    matrix, so activation memory is O(block_size × hidden_size) — independent
    of seq_len.  The dominant term is the fp32 logits buffer written by the
    LM head.

    Per-layer intermediates are counted at their peak (only one layer live at
    a time during sequential execution).
    """
    n = batch * block_size

    # fp32 logits buffer written by the LM head
    logits = n * VOCAB_SIZE * FP32

    # Layer activations (peak over one layer; layers execute sequentially)
    residual = 2 * n * HIDDEN_SIZE * BF16           # residual input + output
    q        = n * NUM_HEADS * HEAD_DIM * BF16       # Q projection
    kv_new   = 2 * n * NUM_KV_HEADS * HEAD_DIM * BF16  # new K + V tokens
    attn_out = n * HIDDEN_SIZE * BF16               # attention output

    # FFN: dense for layer 0, MoE for layers 1–19; take the larger peak
    ffn_dense = n * DENSE_INTERMEDIATE * 2 * BF16   # gate + up projections
    ffn_moe   = n * (NUM_EXPERTS_PER_TOK + NUM_SHARED_EXPERTS) * MOE_INTERMEDIATE * 2 * BF16
    ffn       = max(ffn_dense, ffn_moe)

    per_layer = residual + q + kv_new + attn_out + ffn

    # At the final layer the hidden state and logits buffer coexist
    return per_layer + logits


def run_sweep(
    seq_lens: list[int] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    batch_size: int = 1,
    out_path: str = "profile_out/llada2_analytical_seq_sweep.csv",
) -> None:
    if seq_lens is None:
        seq_lens = [64, 128, 256, 512, 1024, 2048, 4096, 8192]

    act_b = activation_bytes(block_size, batch_size)
    rows  = []

    for seq_len in seq_lens:
        kv_b   = kv_bytes(seq_len)
        peak_b = WEIGHTS_BYTES + kv_b + act_b
        rows.append({
            "model":          "llada2.1-mini",
            "batch_size":     batch_size,
            "in_len":         seq_len // 2,
            "out_len":        seq_len // 2,
            "seq_len":        seq_len,
            "weights_gb":     WEIGHTS_GB,
            "kv_cache_gb":    kv_b  / GiB,
            "activations_gb": act_b / GiB,
            "peak_total_gb":  peak_b / GiB,
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fields = ["model", "batch_size", "in_len", "out_len", "seq_len",
              "weights_gb", "kv_cache_gb", "activations_gb", "peak_total_gb"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"[info] block_size={block_size}  act={act_b/GiB:.5f} GB (constant)")
    print(f"[info] wrote {out_path}")
    print(f"{'seq_len':>8}  {'kv_gb':>10}  {'act_gb':>10}  {'peak_gb':>10}")
    for r in rows:
        print(f"{r['seq_len']:>8}  {r['kv_cache_gb']:>10.5f}  "
              f"{r['activations_gb']:>10.5f}  {r['peak_total_gb']:>10.3f}")


if __name__ == "__main__":
    run_sweep()
