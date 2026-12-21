"""
Block-size sweep memory profiling for LLaDA2.1-mini.

Fixes in_len=128 and out_len=2048, sweeps block_size over
[1, 4, 16, 64, 256, 1024] with steps_per_block=1 (default).

The measurement is based on two directly observed per-step quantities:

  kv_per_block  = alloc_AFTER_forward - alloc_BEFORE_forward
                  KV bytes committed to cache each time one block is finished.
                  Should scale proportionally to block_size.

  act_spike     = peak_WITHIN_forward - alloc_AFTER_forward
                  Transient bytes allocated inside forward() that are freed
                  before it returns (intermediate activations, attention scores).
                  Should also scale proportionally to block_size.

No heuristic decomposition is needed: both quantities are measured directly
by hooking into model.forward() to record alloc before, reset the CUDA peak
counter, then read alloc + peak after.

Output: profile_out/llada2_block_sweep.csv

Example:
    python profile_block_sweep.py
    python profile_block_sweep.py --block-sizes 1 4 16 64 256 1024 \\
        --in-len 128 --out-len 2048 --steps-per-block 1
"""

import argparse
import csv
import gc
import os
import statistics
from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch


# ---------------------------------------------------------------------------
# Compatibility shim: create_bidirectional_mask missing in transformers <=4.57
# ---------------------------------------------------------------------------

def _patch_transformers_bidirectional_mask():
    import transformers.masking_utils as _mu
    if hasattr(_mu, "create_bidirectional_mask"):
        return

    def create_bidirectional_mask(config, inputs_embeds: torch.Tensor, attention_mask):
        batch_size, seq_len = inputs_embeds.shape[:2]
        dtype = inputs_embeds.dtype
        device = inputs_embeds.device

        if isinstance(attention_mask, torch.Tensor) and attention_mask.dim() == 4:
            return attention_mask

        if config._attn_implementation not in _mu.ALL_MASK_ATTENTION_FUNCTIONS._global_mapping:
            return None

        if attention_mask is None:
            return None

        attn_mask_bool = attention_mask.to(device=device, dtype=torch.bool)
        if attn_mask_bool.all():
            return None

        cache_position = torch.arange(seq_len, device=device)
        mask_interface = _mu.ALL_MASK_ATTENTION_FUNCTIONS[config._attn_implementation]

        def _bidirectional_fn(batch_idx, head_idx, q_idx, kv_idx):
            return True

        return mask_interface(
            batch_size=batch_size,
            cache_position=cache_position,
            kv_length=seq_len,
            kv_offset=0,
            mask_function=_bidirectional_fn,
            attention_mask=attn_mask_bool,
            allow_is_causal_skip=False,
            dtype=dtype,
            config=config,
        )

    _mu.create_bidirectional_mask = create_bidirectional_mask


_patch_transformers_bidirectional_mask()


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

def gb(x_bytes: int) -> float:
    return x_bytes / (1024 ** 3)


def cuda_sync_and_collect():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def cur_alloc_bytes() -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.memory_allocated()


def peak_alloc_bytes() -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.max_memory_allocated()


# ---------------------------------------------------------------------------
# Dummy input helper
# ---------------------------------------------------------------------------

def make_dummy_input_ids(
    batch_size: int,
    in_len: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    safe_vocab = max(100, vocab_size - 1024)
    return torch.randint(
        low=0, high=safe_vocab,
        size=(batch_size, in_len),
        dtype=torch.long, device=device,
    )


# ---------------------------------------------------------------------------
# Per-step recorder
# ---------------------------------------------------------------------------

class PerStepRecorder:
    """
    Records (alloc_before, alloc_after, peak_during) for each forward call.

    alloc_before  = cur_alloc right before model.forward() is called
    alloc_after   = cur_alloc right after model.forward() returns
    peak_during   = CUDA max_alloc between the reset-before and read-after

    Derived quantities:
      kv_added    = alloc_after - alloc_before  (persistent new KV written)
      act_spike   = peak_during - alloc_after   (transient activation freed by forward)
    """
    def __init__(self):
        self.before: List[int] = []
        self.after: List[int] = []
        self.peak: List[int] = []

    def reset(self):
        self.before.clear()
        self.after.clear()
        self.peak.clear()

    # called by the hook
    def record(self, before: int, after: int, peak: int):
        self.before.append(before)
        self.after.append(after)
        self.peak.append(peak)

    def kv_added(self) -> List[int]:
        return [a - b for b, a in zip(self.before, self.after)]

    def act_spike(self) -> List[int]:
        return [p - a for a, p in zip(self.after, self.peak)]


# ===========================================================================
#  LLaDA2.1-mini runner
# ===========================================================================

class Llada2Runner:
    def __init__(self, hf_id: str, dtype: torch.dtype, device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, trust_remote_code=True, torch_dtype=dtype,
        ).to(device).eval()
        self.device = device
        self.vocab_size = self.model.config.vocab_size

    def build_inputs(self, batch_size: int, in_len: int) -> torch.Tensor:
        return make_dummy_input_ids(batch_size, in_len, self.vocab_size, self.device)

    @torch.no_grad()
    def warmup(self, batch_size: int):
        ids = self.build_inputs(batch_size, in_len=16)
        _ = self.model.generate(
            inputs=ids,
            eos_early_stop=False,
            gen_length=16,
            block_length=8,
            steps=4,
            temperature=0.0,
        )
        cuda_sync_and_collect()

    @contextmanager
    def _per_step_hook(self, recorder: PerStepRecorder):
        """
        Wraps model.forward to capture (alloc_before, alloc_after, peak_during)
        for each call.  The CUDA peak counter is reset before every forward so
        peak_during is the maximum ONLY within that one call.
        """
        original = self.model.forward

        def wrapped(*args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            before = cur_alloc_bytes()
            reset_peak()
            out = original(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            after = cur_alloc_bytes()
            peak = peak_alloc_bytes()
            recorder.record(before, after, peak)
            return out

        self.model.forward = wrapped
        try:
            yield
        finally:
            self.model.forward = original

    @torch.no_grad()
    def run_inference(
        self, batch_size: int, in_len: int, out_len: int,
        block_length: int, steps: int,
    ) -> PerStepRecorder:
        ids = self.build_inputs(batch_size, in_len)
        cuda_sync_and_collect()

        recorder = PerStepRecorder()
        with self._per_step_hook(recorder):
            _ = self.model.generate(
                inputs=ids,
                eos_early_stop=False,
                gen_length=out_len,
                block_length=block_length,
                steps=steps,
                temperature=0.0,
            )

        del ids
        cuda_sync_and_collect()
        return recorder


# ===========================================================================
#  Summarise per-step traces into row metrics
# ===========================================================================

def summarise(
    rec: PerStepRecorder,
    weights_bytes: int,
    baseline_residual_bytes: int,
) -> dict:
    """
    From a PerStepRecorder, compute the metrics reported in the CSV.

    kv_per_block_gb:
        Mean KV bytes written per completed block.
        Averaged over calls 1..N (skip call 0 which also includes the prompt
        prefill KV that gets written on the first forward).
        Expected to scale ~linearly with block_size.

    act_spike_gb:
        Mean transient activation spike per forward call (peak_during - alloc_after).
        Averaged over all calls.
        Expected to scale ~linearly with block_size.

    max_live_gb:
        Maximum sustained allocation observed at the END of any forward call
        (alloc_after). This is what the GPU must hold between steps: weights +
        accumulated KV + steady-state bookkeeping.

    peak_total_gb:
        Maximum peak observed across all forward calls (peak_during).
        = max_live + max_act_spike, i.e., the worst-case instantaneous footprint.
    """
    kv = rec.kv_added()   # list[int], bytes
    spike = rec.act_spike()

    # Skip step 0 for kv_per_block: it includes prompt prefill KV on top of
    # block-0 KV, so it's not representative of a "normal" inter-block growth.
    kv_steady = kv[1:] if len(kv) > 1 else kv
    mean_kv = statistics.mean(kv_steady) if kv_steady else 0
    mean_spike = statistics.mean(spike) if spike else 0

    max_live = max(rec.after) if rec.after else 0
    max_peak = max(rec.peak) if rec.peak else 0

    return {
        "weights_gb":      gb(weights_bytes),
        "kv_per_block_gb": gb(mean_kv),
        "act_spike_gb":    gb(mean_spike),
        "max_live_gb":     gb(max_live),
        "peak_total_gb":   gb(max_peak),
    }


# ===========================================================================
#  CSV writer
# ===========================================================================

FIELDNAMES = [
    "model", "batch_size", "in_len", "out_len",
    "block_size", "num_blocks", "steps_per_block",
    "weights_gb",
    "kv_per_block_gb",   # mean KV bytes added per completed block
    "act_spike_gb",      # mean transient activation spike per forward call
    "max_live_gb",       # max alloc at end of any forward (weights + KV peak)
    "peak_total_gb",     # max alloc during any forward (max_live + act_spike)
]


def write_csv(path: str, rows: List[dict]):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        for row in rows:
            w.writerow(row)


# ===========================================================================
#  CLI
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Block-size sweep for LLaDA2.1-mini.")
    p.add_argument("--hf-id", default="inclusionAI/LLaDA2.1-mini")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--in-len", type=int, default=128)
    p.add_argument("--out-len", type=int, default=2048)
    p.add_argument(
        "--block-sizes", type=int, nargs="+",
        default=[1, 4, 16, 64, 256, 1024],
        help="Block sizes to sweep (each must divide out_len).",
    )
    p.add_argument(
        "--steps-per-block", type=int, default=1,
        help="Denoising steps per block (fixed across all block sizes). "
             "Total steps = steps_per_block * num_blocks.",
    )
    p.add_argument("--out-dir", default="profile_out")
    return p.parse_args()


def resolve_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[s]


def main():
    args = parse_args()
    dtype = resolve_dtype(args.dtype)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    steps_per_block = args.steps_per_block

    print(
        f"[info] model={args.hf_id} dtype={args.dtype} device={args.device} "
        f"batch_size={args.batch_size} in_len={args.in_len} out_len={args.out_len} "
        f"steps_per_block={steps_per_block} block_sizes={args.block_sizes}",
        flush=True,
    )

    for bs in args.block_sizes:
        if args.out_len % bs != 0:
            raise ValueError(f"block_size={bs} does not divide out_len={args.out_len}")

    # -------------------- Load model & snapshot weights --------------------
    cuda_sync_and_collect()
    pre_load = cur_alloc_bytes()

    runner = Llada2Runner(args.hf_id, dtype, device)

    cuda_sync_and_collect()
    weights_bytes = cur_alloc_bytes() - pre_load
    print(f"[info] weights: {gb(weights_bytes):.3f} GB", flush=True)

    # -------------------- Warmup --------------------
    print("[info] warming up ...", flush=True)
    runner.warmup(args.batch_size)
    cuda_sync_and_collect()
    baseline_residual = max(0, cur_alloc_bytes() - weights_bytes)
    print(f"[info] warmup done. baseline_residual={gb(baseline_residual):.4f} GB", flush=True)

    # -------------------- Block-size sweep --------------------
    rows: List[dict] = []
    print(f"[info] sweeping {len(args.block_sizes)} block sizes: {args.block_sizes}", flush=True)

    for block_size in args.block_sizes:
        num_blocks = args.out_len // block_size
        steps = steps_per_block * num_blocks

        cuda_sync_and_collect()

        try:
            rec = runner.run_inference(
                args.batch_size, args.in_len, args.out_len,
                block_length=block_size, steps=steps,
            )
            metrics = summarise(rec, weights_bytes, baseline_residual)
        except torch.cuda.OutOfMemoryError as e:
            print(f"[oom] block_size={block_size}: {e}", flush=True)
            cuda_sync_and_collect()
            metrics = {
                "weights_gb":      gb(weights_bytes),
                "kv_per_block_gb": float("nan"),
                "act_spike_gb":    float("nan"),
                "max_live_gb":     float("nan"),
                "peak_total_gb":   float("nan"),
            }

        row = {
            "model": "llada2",
            "batch_size": args.batch_size,
            "in_len": args.in_len,
            "out_len": args.out_len,
            "block_size": block_size,
            "num_blocks": num_blocks,
            "steps_per_block": steps_per_block,
            **metrics,
        }
        rows.append(row)
        print(
            f"[sweep] block_size={block_size:5d}  num_blocks={num_blocks:4d}  "
            f"kv_per_block={row['kv_per_block_gb']*1024:.1f} MB  "
            f"act_spike={row['act_spike_gb']*1024:.1f} MB  "
            f"max_live={row['max_live_gb']:.3f} GB  "
            f"peak={row['peak_total_gb']:.3f} GB",
            flush=True,
        )

    out_path = os.path.join(args.out_dir, "llada2_block_sweep.csv")
    write_csv(out_path, rows)
    print(f"[info] wrote {out_path}", flush=True)
    print("[info] done.", flush=True)


if __name__ == "__main__":
    main()
