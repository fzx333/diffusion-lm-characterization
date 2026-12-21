"""
Memory profiling for LLaDA-8B with dLLM-Cache's adaptive feature-caching
optimization (https://github.com/maomaocun/dLLM-cache, Liu et al., "dLLM-Cache:
Accelerating Diffusion Large Language Models with Adaptive Caching", ICML 2026).

Companion to profile_memory.py, which profiles vanilla (uncached) LLaDA --
run that with `--model llada` for the baseline to compare against, and to
profile_memory_fastdllm.py, which profiles the same model under Fast-dLLM's
KV-cache decoding. This script only covers LLaDA, and only the
sequence-length memory-breakdown sweep (no per-step allocation trace):

    <tag>_seq_sweep.csv -- peak/weights/kv/activation memory vs seq_len

dLLM-Cache works differently from Fast-dLLM: instead of an explicit KV cache
threaded through generate(), it monkey-patches each transformer block's
forward/attention/rotary-embedding methods (register_cache_LLaDA, vendored
in ./dllm_cache/hooks/cache_hook_LLaDA.py) so every block transparently
reuses cached K/V, attention-output, and MLP-output features for the prompt
and already-decoded generation tokens, refreshing each on its own interval
(--prompt-interval-steps / --gen-interval-steps) instead of recomputing them
every denoising step. A dLLMCache singleton (./dllm_cache/cache/Cache.py)
holds those cached tensors for the lifetime of one generate() call -- that's
the closest analog to a "KV cache" here (even though, like all diffusion
LLMs, there's no literal autoregressive KV cache), so this script samples
`torch.cuda.memory_allocated()` while it's still alive, the same technique
profile_memory.py's LlamaRunner and profile_memory_fastdllm.py use.

Examples:
    python profile_memory_dllmcache.py \
        --pairs 32,32 32,96 32,224 32,480

    python profile_memory_dllmcache.py \
        --in-lens 256 512 1024 --out-lens 256 512 1024 \
        --gen-interval-steps 7 --prompt-interval-steps 100 --transfer-ratio 0.25
        # block_length defaults to out_len, steps defaults to out_len
"""

import argparse
import gc
import csv
import math
import os
import sys
from dataclasses import asdict
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dllm_cache.cache import dLLMCache, dLLMCacheConfig  # noqa: E402
from dllm_cache.hooks import register_cache_LLaDA  # noqa: E402


HF_ID = "GSAI-ML/LLaDA-8B-Base"
LLADA_MASK_ID = 126336  # per LLaDA's guidelines; matches profile_memory.py
TF_BLOCK_MODULE_KEY = "model.transformer.blocks"


# ---------------------------------------------------------------------------
# Memory helpers (same semantics as profile_memory.py)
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
# Dummy prompt helper
# ---------------------------------------------------------------------------

def make_dummy_input_ids(
    batch_size: int, in_len: int, vocab_size: int, device: torch.device,
) -> torch.Tensor:
    """(batch_size, in_len) random token ids, avoiding the mask id / reserved
    top-of-vocab region (mask token 126336 is well above this safety margin)."""
    safe_vocab = max(100, vocab_size - 1024)
    return torch.randint(
        low=0, high=safe_vocab, size=(batch_size, in_len), dtype=torch.long, device=device,
    )


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------

def write_sweep_csv(path: str, rows: List[dict]):
    fieldnames = [
        "model", "batch_size", "in_len", "out_len", "seq_len",
        "weights_gb", "kv_cache_gb",
        "activations_gb", "peak_total_gb",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


# ===========================================================================
#  dLLM-Cache generation (adapted from
#  https://github.com/maomaocun/dLLM-cache/blob/main/utils/generate_function.py)
#
#  Adaptations vs. upstream:
#    - the cfg_scale>0 branch (classifier-free-guidance caching, keyed off
#      dLLMCacheConfig.cfg_interval_steps) is dropped: profile_memory.py's
#      baseline LladaRunner always runs at cfg_scale=0, so this keeps the
#      cached vs. uncached comparison apples-to-apples.
#    - the actual per-layer caching happens inside cache_hook_feature
#      (dllm_cache/hooks/cache_hook_LLaDA.py), installed onto every
#      transformer block's .forward() by register_cache_LLaDA. This
#      function otherwise is the same block-wise denoising loop as vanilla
#      LLaDA generate() -- dLLM-Cache is transparent to the caller.
# ===========================================================================

def _add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0:
        return logits.exp()
    noise = torch.rand_like(logits)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def _get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = base.expand(-1, steps).clone()
    if remainder.sum() > 0:
        indices = torch.arange(steps, device=mask_index.device)
        mask = indices.unsqueeze(0) < remainder
        num_transfer_tokens[mask] += 1
    return num_transfer_tokens.to(torch.int64)


@torch.no_grad()
def dllm_cache_generate(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = LLADA_MASK_ID,
) -> torch.Tensor:
    batch_size, prompt_length = input_ids.shape
    x = torch.full(
        (batch_size, prompt_length + gen_length), mask_id, dtype=torch.long, device=model.device,
    )
    x[:, :prompt_length] = input_ids

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    # Resets the dLLMCache singleton's per-layer prompt/gen feature store and
    # tells it where the prompt ends, so cache_hook_feature knows which slice
    # of each block's input is "prompt" (rarely refreshed) vs. "gen" (refreshed
    # every gen_interval_steps).
    feature_cache = dLLMCache()
    feature_cache.reset_cache(prompt_length)

    for num_block in range(num_blocks):
        start_idx = prompt_length + num_block * block_length
        end_idx = prompt_length + (num_block + 1) * block_length

        block_mask_index = x[:, start_idx:end_idx] == mask_id
        num_transfer_tokens = _get_num_transfer_tokens(block_mask_index, steps_per_block)

        for i in range(steps_per_block):
            mask_index = x == mask_id
            logits = model(x, attention_mask=attention_mask).logits[:, prompt_length:]
            logits_with_noise = _add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, (num_block + 1) * block_length:] = -math.inf

            x0 = torch.where(mask_index[:, prompt_length:], x0, x[:, prompt_length:])
            confidence = torch.where(
                mask_index[:, prompt_length:], x0_p, torch.full_like(x0_p, -math.inf),
            )

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                k = int(num_transfer_tokens[j, i].item())
                if k > 0:
                    select_index = torch.topk(confidence[j], k=k).indices
                    transfer_index[j, select_index] = True
            x[:, prompt_length:][transfer_index] = x0[transfer_index]
            del logits

    return x


# ===========================================================================
#  Runner
# ===========================================================================

class DLLMCacheLladaRunner:
    def __init__(
        self, hf_id: str, dtype: torch.dtype, device: torch.device, cache_cfg: dLLMCacheConfig,
    ):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            hf_id, trust_remote_code=True, torch_dtype=dtype,
        ).to(device).eval()
        self.device = device
        self.vocab_size = self.model.config.vocab_size

        dLLMCache.new_instance(**asdict(cache_cfg))
        register_cache_LLaDA(self.model, TF_BLOCK_MODULE_KEY)

    def build_inputs(self, batch_size: int, in_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ids = make_dummy_input_ids(batch_size, in_len, self.vocab_size, self.device)
        am = torch.ones_like(ids)
        return ids, am

    @torch.no_grad()
    def warmup(self, batch_size: int):
        prompt, am = self.build_inputs(batch_size, in_len=16)
        dllm_cache_generate(
            self.model, prompt, am, steps=8, gen_length=8, block_length=8, temperature=0.0,
        )
        # Drop the warmup call's retained per-layer cache tensors before we
        # snapshot the persistent baseline residual -- otherwise a slice of
        # dLLM-Cache's own footprint would get folded into the baseline and
        # silently subtracted out of every sweep row's kv_cache_gb.
        dLLMCache().init()
        cuda_sync_and_collect()

    @torch.no_grad()
    def run_inference(
        self, batch_size: int, in_len: int, out_len: int, block_length: int, steps: int,
    ) -> Tuple[int, int]:
        """Returns (peak_bytes, end_alloc_bytes). end_alloc is sampled after
        dropping the generate() I/O tensors (prompt/attention_mask/output)
        but while the dLLMCache singleton's per-layer prompt/gen K/V +
        attention + MLP feature caches are still alive, so it captures
        weights + dLLM-Cache's live footprint (same approach as
        LlamaRunner.run_inference_capture_kv in profile_memory.py)."""
        prompt, am = self.build_inputs(batch_size, in_len)
        cuda_sync_and_collect()
        reset_peak()

        x = dllm_cache_generate(
            self.model, prompt, am, steps=steps, gen_length=out_len, block_length=block_length,
            temperature=0.0, remasking="low_confidence", mask_id=LLADA_MASK_ID,
        )

        torch.cuda.synchronize()
        peak = peak_alloc_bytes()
        del x, prompt, am
        torch.cuda.synchronize()
        end_alloc = cur_alloc_bytes()
        cuda_sync_and_collect()
        return peak, end_alloc


# ===========================================================================
#  Driver
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="cuda")

    p.add_argument(
        "--pairs", type=str, nargs="+", default=None,
        help="List of explicit 'in_len,out_len' pairs, e.g. "
             "--pairs 32,32 64,64 128,128. Overrides --in-lens/--out-lens.",
    )
    p.add_argument("--in-lens", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--out-lens", type=int, nargs="+", default=[256, 512, 1024])

    p.add_argument("--block-length", type=int, default=None,
                   help="Block size. Default: out_len (single block), "
                        "matching profile_memory.py's --model llada.")
    p.add_argument("--steps", type=int, default=None,
                   help="Total denoising steps. Default: out_len.")

    # dLLM-Cache knobs (defaults match dLLM-cache's demo_LLaDA.py).
    p.add_argument("--prompt-interval-steps", type=int, default=100,
                   help="Refresh the cached prompt K/V/attn/MLP every N steps.")
    p.add_argument("--gen-interval-steps", type=int, default=7,
                   help="Refresh the cached generation-region K/V/attn/MLP every N steps.")
    p.add_argument("--cfg-interval-steps", type=int, default=1,
                   help="Unused at cfg_scale=0, kept for config-shape parity with upstream.")
    p.add_argument("--transfer-ratio", type=float, default=0.25,
                   help="Fraction of gen tokens partially refreshed (by cosine-similarity "
                        "drift) on steps that don't fully refresh the gen region.")

    p.add_argument("--out-dir", default="profile_out")
    return p.parse_args()


def resolve_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[s]


def resolve_block_length(args, out_len: int) -> int:
    return args.block_length if args.block_length is not None else out_len


def resolve_steps(args, out_len: int) -> int:
    return args.steps if args.steps is not None else out_len


def build_sweep_pairs(args) -> List[Tuple[int, int]]:
    if args.pairs:
        pairs: List[Tuple[int, int]] = []
        for s in args.pairs:
            parts = s.split(",")
            if len(parts) != 2:
                raise ValueError(f"--pairs entries must be 'in,out'; got {s!r}")
            pairs.append((int(parts[0]), int(parts[1])))
        return pairs
    return [(i, o) for i in args.in_lens for o in args.out_lens]


def measure_diffusion(peak_bytes: int, end_alloc_bytes: int,
                       weights_bytes: int, baseline_residual_bytes: int = 0) -> dict:
    """Same decomposition as profile_memory.py's measure_diffusion, except
    kv_bytes is now expected to be genuinely non-zero: dLLM-Cache's whole
    point is to keep persistent per-layer prompt/gen features across
    denoising steps instead of recomputing full attention + MLP every step."""
    kv_bytes = max(0, end_alloc_bytes - weights_bytes - baseline_residual_bytes)
    act_bytes = max(0, peak_bytes - weights_bytes - kv_bytes)
    return {
        "weights_gb": gb(weights_bytes),
        "kv_cache_gb": gb(kv_bytes),
        "activations_gb": gb(act_bytes),
        "peak_total_gb": gb(peak_bytes),
    }


def main():
    args = parse_args()
    dtype = resolve_dtype(args.dtype)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    model_tag = "llada_dllmcache"

    cache_cfg = dLLMCacheConfig(
        prompt_interval_steps=args.prompt_interval_steps,
        gen_interval_steps=args.gen_interval_steps,
        cfg_interval_steps=args.cfg_interval_steps,
        transfer_ratio=args.transfer_ratio,
    )

    print(f"[info] model={model_tag} hf_id={HF_ID} dtype={args.dtype} "
          f"device={args.device} batch_size={args.batch_size} "
          f"prompt_interval_steps={args.prompt_interval_steps} "
          f"gen_interval_steps={args.gen_interval_steps} "
          f"transfer_ratio={args.transfer_ratio}", flush=True)

    # -------------------- Load model & snapshot weights --------------------
    cuda_sync_and_collect()
    pre_load_alloc = cur_alloc_bytes()

    runner = DLLMCacheLladaRunner(HF_ID, dtype, device, cache_cfg)

    cuda_sync_and_collect()
    post_load_alloc = cur_alloc_bytes()
    weights_bytes = post_load_alloc - pre_load_alloc
    print(f"[info] weights allocated: {gb(weights_bytes):.3f} GB "
          f"(snapshot of cur_alloc post-load minus pre-load)", flush=True)

    # -------------------- Warmup ONCE --------------------
    print("[info] warming up...", flush=True)
    runner.warmup(args.batch_size)
    cuda_sync_and_collect()
    post_warmup_alloc = cur_alloc_bytes()
    baseline_residual_bytes = max(0, post_warmup_alloc - weights_bytes)
    print(f"[info] warmup done. baseline_residual={gb(baseline_residual_bytes):.4f} GB "
          f"(persistent above-weights footprint after warmup)", flush=True)

    # ============================================================
    #  Sweep: peak / weights / kv / activations across seq lengths
    # ============================================================
    sweep_rows: List[dict] = []
    sweep_pairs = build_sweep_pairs(args)
    print(f"[info] starting sequence-length sweep over {len(sweep_pairs)} (in, out) pairs", flush=True)
    for in_len, out_len in sweep_pairs:
        cuda_sync_and_collect()
        reset_peak()

        try:
            bl = resolve_block_length(args, out_len)
            st = resolve_steps(args, out_len)
            peak, end_alloc = runner.run_inference(
                args.batch_size, in_len, out_len, block_length=bl, steps=st,
            )
            metrics = measure_diffusion(
                peak, end_alloc, weights_bytes, baseline_residual_bytes=baseline_residual_bytes,
            )
        except torch.cuda.OutOfMemoryError as e:
            print(f"[oom] in_len={in_len} out_len={out_len}: {e}", flush=True)
            cuda_sync_and_collect()
            metrics = {"weights_gb": gb(weights_bytes),
                       "kv_cache_gb": float("nan"),
                       "activations_gb": float("nan"),
                       "peak_total_gb": float("nan")}

        row = {
            "model": model_tag,
            "batch_size": args.batch_size,
            "in_len": in_len,
            "out_len": out_len,
            "seq_len": in_len + out_len,
            **metrics,
        }
        sweep_rows.append(row)
        print(f"[sweep] in={in_len} out={out_len} "
              f"peak={row['peak_total_gb']:.3f} GB "
              f"weights={row['weights_gb']:.3f} "
              f"kv={row['kv_cache_gb']:.3f} "
              f"act={row['activations_gb']:.3f}", flush=True)

    sweep_path = os.path.join(args.out_dir, f"{model_tag}_seq_sweep.csv")
    write_sweep_csv(sweep_path, sweep_rows)
    print(f"[info] wrote {sweep_path}", flush=True)
    print("[info] done.", flush=True)


if __name__ == "__main__":
    main()
