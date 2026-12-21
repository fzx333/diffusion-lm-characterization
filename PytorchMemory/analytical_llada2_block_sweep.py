#!/usr/bin/env python3
"""
Analytical block-size sweep for LLaDA2.1-mini assuming an optimized
implementation with proper KV caching and flash attention.

Sweeps over block_size at fixed (in_len, out_len).

With KV cache + flash attention:
  kv_per_block  = KV for the new block's tokens only
                = 2 × layers × kv_heads × head_dim × block_size × bf16_bytes

  act_spike     = peak activation for one block forward pass (block_size tokens)
                = logits buffer (fp32 × block_size × vocab_size)   [dominant]
                + per-layer residuals / QKV / FFN intermediates
                Both scale linearly with block_size; constant w.r.t. seq_len.

  kv_total      = KV for all committed tokens at peak (last block)
                = 2 × layers × kv_heads × head_dim × (in_len + out_len) × bf16
                Constant w.r.t. block_size.

  max_live      = weights + kv_total + act_spike
  peak_total    = max_live  (no other allocation above max_live in analytical model)

Output format matches profile_out/llada2_block_sweep.csv.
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
DENSE_INTERMEDIATE   = 5120   # layer 0 (first_k_dense_replace=1)
MOE_INTERMEDIATE     = 512    # per-expert
NUM_EXPERTS_PER_TOK  = 8
NUM_SHARED_EXPERTS   = 1

BF16 = 2
FP32 = 4
GiB  = 1024 ** 3

WEIGHTS_GB    = 30.27850580215454
WEIGHTS_BYTES = int(WEIGHTS_GB * GiB)


def kv_bytes_for(n_tokens: int) -> int:
    return 2 * NUM_LAYERS * NUM_KV_HEADS * HEAD_DIM * n_tokens * BF16


def act_spike_bytes(block_size: int, batch: int = 1) -> int:
    """
    Peak activation for one block forward pass with KV cache + flash attention.
    Flash attention never materialises the seq_len × seq_len matrix, so this
    is O(block_size) and independent of seq_len.
    """
    n = batch * block_size

    logits   = n * VOCAB_SIZE * FP32                                      # dominant
    residual = 2 * n * HIDDEN_SIZE * BF16
    q        = n * NUM_HEADS * HEAD_DIM * BF16
    kv_new   = 2 * n * NUM_KV_HEADS * HEAD_DIM * BF16
    attn_out = n * HIDDEN_SIZE * BF16
    ffn_dense = n * DENSE_INTERMEDIATE * 2 * BF16
    ffn_moe   = n * (NUM_EXPERTS_PER_TOK + NUM_SHARED_EXPERTS) * MOE_INTERMEDIATE * 2 * BF16
    ffn       = max(ffn_dense, ffn_moe)

    per_layer = residual + q + kv_new + attn_out + ffn
    return per_layer + logits


def run_sweep(
    in_len: int = 128,
    out_len: int = 2048,
    block_sizes: list[int] = None,
    steps_per_block: int = 1,
    batch: int = 1,
    out_path: str = "profile_out/llada2_analytical_block_sweep.csv",
) -> None:
    if block_sizes is None:
        block_sizes = [1, 4, 16, 64, 256, 1024]

    kv_total_b = kv_bytes_for(in_len + out_len)   # constant across block_sizes
    rows = []

    for block_size in block_sizes:
        assert out_len % block_size == 0, f"out_len={out_len} not divisible by block_size={block_size}"
        num_blocks   = out_len // block_size
        kv_block_b   = kv_bytes_for(block_size)
        act_b        = act_spike_bytes(block_size, batch)
        max_live_b   = WEIGHTS_BYTES + kv_total_b + act_b
        rows.append({
            "model":          "llada2.1-mini",
            "batch_size":     batch,
            "in_len":         in_len,
            "out_len":        out_len,
            "block_size":     block_size,
            "num_blocks":     num_blocks,
            "steps_per_block": steps_per_block,
            "weights_gb":     WEIGHTS_GB,
            "kv_per_block_gb": kv_block_b / GiB,
            "act_spike_gb":   act_b / GiB,
            "max_live_gb":    max_live_b / GiB,
            "peak_total_gb":  max_live_b / GiB,
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fields = ["model", "batch_size", "in_len", "out_len", "block_size", "num_blocks",
              "steps_per_block", "weights_gb", "kv_per_block_gb", "act_spike_gb",
              "max_live_gb", "peak_total_gb"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"[info] in_len={in_len}  out_len={out_len}  kv_total={kv_total_b/GiB:.5f} GB (constant)")
    print(f"[info] wrote {out_path}")
    print(f"{'block_size':>12}  {'num_blocks':>10}  {'kv_per_block_gb':>16}  "
          f"{'act_spike_gb':>13}  {'max_live_gb':>12}")
    for r in rows:
        print(f"{r['block_size']:>12}  {r['num_blocks']:>10}  {r['kv_per_block_gb']:>16.6f}  "
              f"{r['act_spike_gb']:>13.6f}  {r['max_live_gb']:>12.3f}")


if __name__ == "__main__":
    run_sweep()
