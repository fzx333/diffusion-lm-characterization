"""
Memory profiling for LLaDA-8B with Fast-dLLM's KV-cache optimizations
(https://github.com/NVlabs/Fast-dLLM, v1/llada, Wu et al. 2025 arXiv:2505.22618).

Companion to profile_memory.py, which profiles vanilla (uncached) LLaDA --
run that with `--model llada` for the baseline to compare against. This
script only covers LLaDA, and only the sequence-length memory-breakdown
sweep (no per-step allocation trace):

    <tag>_seq_sweep.csv -- peak/weights/kv/activation memory vs seq_len

Fast-dLLM ships two block-wise KV-cache decoding strategies for LLaDA:
  * prefix cache -- caches only already-finalized tokens (prompt + past
    blocks); the open block + remainder is recomputed each step.
  * dual cache -- caches the *entire* sequence (including still-masked
    future tokens) after one full forward per block, then splices each
    step's new K/V into that cache in place (`replace_position`), so only
    the open block is ever recomputed.
Pick one per invocation via --cache-mode, matching the "run only one
model/mode per invocation" convention of profile_memory.py.

Both strategies need a model class that accepts `past_key_values` /
`replace_position`, which the standard HF trust_remote_code LLaDA class
(GSAI-ML/LLaDA-8B-Base on the Hub) does not support. So this script uses
the vendored LLaDAModelLM in ./fastdllm_llada_model (copied verbatim from
Fast-dLLM; see its README.md for provenance) -- same weights
(GSAI-ML/LLaDA-8B-Base), same architecture, plus cache support.

There's no explicit "hook" needed to capture the KV cache (unlike the
DreamRunner/Llada2Runner forward-hooks in profile_memory.py): the adapted
generate_with_{prefix,dual}_cache functions below just return their
`past_key_values` object alongside the generated sequence, so the caller
can sample `torch.cuda.memory_allocated()` while it's still referenced --
the same technique profile_memory.py's LlamaRunner uses for AR KV cache.

Examples:
    python profile_memory_fastdllm.py --cache-mode prefix \
        --pairs 32,32 32,96 32,224 32,480

    python profile_memory_fastdllm.py --cache-mode dual \
        --pairs 32,32 32,96 32,224 32,480
        # block_length defaults to out_len, steps defaults to out_len
"""

import argparse
import csv
import gc
import os
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastdllm_llada_model import LLaDAModelLM  # noqa: E402


HF_ID = "GSAI-ML/LLaDA-8B-Base"
LLADA_MASK_ID = 126336  # per LLaDA's guidelines; matches profile_memory.py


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
#  Fast-dLLM generation (adapted from
#  https://github.com/NVlabs/Fast-dLLM/blob/main/v1/llada/generate.py)
#
#  Adaptations vs. upstream:
#    - threshold/factor (confidence-threshold parallel decoding) dropped;
#      always uses the fixed top-k-per-step schedule, matching the
#      steps == out_len convention profile_memory.py uses for baseline
#      LLaDA. Parallel decoding changes step *count*, not per-step tensor
#      shapes, so it isn't expected to move the memory breakdown much.
#    - both generate_with_*_cache functions return `past_key_values` as a
#      third value (upstream lets it fall out of scope) so callers can
#      sample allocator state while the cache is still referenced.
# ===========================================================================

def _add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel


def _get_num_transfer_tokens(block_mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    """block_mask_index: (B, L) bool. Returns (B, steps) long: how many
    tokens to unmask at each step per batch row (LLaDA's even schedule)."""
    device = block_mask_index.device
    total = block_mask_index.sum(dim=1)
    base = torch.div(total, steps, rounding_mode="floor")
    rem = total - base * steps
    num_transfer_tokens = base.unsqueeze(1).expand(-1, steps).clone()
    cols = torch.arange(steps, device=device).unsqueeze(0)
    num_transfer_tokens += (cols < rem.unsqueeze(1)).to(torch.long)
    return num_transfer_tokens


def _get_transfer_index(
    logits: torch.Tensor,
    temperature: float,
    remasking: str,
    mask_index: torch.Tensor,   # (B, L) bool
    x: torch.Tensor,            # (B, L) long
    num_transfer_tokens: torch.Tensor,  # (B,) or (B, 1) long
) -> Tuple[torch.Tensor, torch.Tensor]:
    logits_with_noise = _add_gumbel_noise(logits, temperature=temperature)
    x0 = torch.argmax(logits_with_noise, dim=-1)

    if remasking == "low_confidence":
        p = F.softmax(logits.to(torch.float64), dim=-1)
        x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
    elif remasking == "random":
        x0_p = torch.rand(x0.shape, device=x0.device, dtype=torch.float64)
    else:
        raise NotImplementedError(remasking)

    x0 = torch.where(mask_index, x0, x)
    neg_inf = torch.tensor(torch.finfo(x0_p.dtype).min, device=x0_p.device, dtype=x0_p.dtype)
    confidence = torch.where(mask_index, x0_p, neg_inf)

    if num_transfer_tokens.dim() == 2 and num_transfer_tokens.size(1) == 1:
        num_transfer_tokens = num_transfer_tokens.squeeze(1)
    num_transfer_tokens = torch.clamp(
        num_transfer_tokens.to(dtype=torch.long, device=confidence.device), min=0,
    )

    _, idx = torch.sort(confidence, dim=1, descending=True)
    B, L = confidence.shape
    cols = torch.arange(L, device=confidence.device).unsqueeze(0).expand(B, L)
    k_expanded = num_transfer_tokens.unsqueeze(1).expand(B, L)
    select_sorted = cols < k_expanded

    transfer_int = torch.zeros(B, L, device=confidence.device, dtype=torch.int8)
    transfer_int = transfer_int.scatter(1, idx, select_sorted.to(torch.int8))
    transfer_index = transfer_int.bool() & mask_index

    return x0, transfer_index


@torch.no_grad()
def generate_with_prefix_cache(
    model, prompt: torch.Tensor, steps: int = 128, gen_length: int = 128, block_length: int = 128,
    temperature: float = 0.0, remasking: str = "low_confidence", mask_id: int = LLADA_MASK_ID,
):
    """Fast-dLLM's prefix-cache decoding: one full-sequence forward per block
    refreshes the cache for finalized tokens; every step within the block
    reuses that cache and only recomputes the open block + remainder.
    Returns (x, nfe, past_key_values)."""
    x = torch.full(
        (prompt.shape[0], prompt.shape[1] + gen_length), mask_id,
        dtype=torch.long, device=model.device,
    )
    x[:, :prompt.shape[1]] = prompt.clone()

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    nfe = 0
    past_key_values = None
    for num_block in range(num_blocks):
        current_block_start = prompt.shape[1] + num_block * block_length
        current_block_end = current_block_start + block_length

        block_mask_index = (x[:, current_block_start:current_block_end] == mask_id)
        num_transfer_tokens = _get_num_transfer_tokens(block_mask_index, steps_per_block)

        output = model(x, use_cache=True)
        past_key_values = output.past_key_values

        mask_index = (x == mask_id)
        mask_index[:, current_block_end:] = False
        x0, transfer_index = _get_transfer_index(
            output.logits, temperature, remasking, mask_index, x, num_transfer_tokens[:, 0],
        )
        x[transfer_index] = x0[transfer_index]

        # Keep only the KV for tokens already finalized before this block.
        past_key_values = [
            tuple(kv[:, :, :current_block_start] for kv in layer_kv)
            for layer_kv in past_key_values
        ]
        nfe += 1

        i = 1
        while (x[:, current_block_start:current_block_end] == mask_id).any():
            nfe += 1
            mask_index = (x[:, current_block_start:] == mask_id)
            mask_index[:, block_length:] = False

            logits = model(
                x[:, current_block_start:], past_key_values=past_key_values, use_cache=True,
            ).logits

            x0, transfer_index = _get_transfer_index(
                logits, temperature, remasking, mask_index,
                x[:, current_block_start:], num_transfer_tokens[:, i],
            )
            x[:, current_block_start:][transfer_index] = x0[transfer_index]
            del logits
            i += 1

    return x, nfe, past_key_values


@torch.no_grad()
def generate_with_dual_cache(
    model, prompt: torch.Tensor, steps: int = 128, gen_length: int = 128, block_length: int = 128,
    temperature: float = 0.0, remasking: str = "low_confidence", mask_id: int = LLADA_MASK_ID,
):
    """Fast-dLLM's DualCache decoding: one full-sequence forward per block
    builds a cache spanning prompt + finalized tokens + the still-masked
    remainder; every step splices the open block's new K/V into that cache
    in place (replace_position) instead of recomputing or growing it.
    Returns (x, nfe, past_key_values)."""
    B = prompt.shape[0]
    Lp = int(prompt.shape[1])
    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0
    steps_per_block = steps // num_blocks

    x = torch.full((B, Lp + gen_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :Lp] = prompt

    nfe = 0
    past_key_values = None
    for nb in range(num_blocks):
        s = Lp + nb * block_length
        e = s + block_length

        block_mask_index = (x[:, s:e] == mask_id)
        num_transfer_tokens = _get_num_transfer_tokens(block_mask_index, steps_per_block)

        out_full = model(x, use_cache=True)
        past_key_values = out_full.past_key_values
        nfe += 1

        replace_position = torch.zeros_like(x, dtype=torch.bool)
        replace_position[:, s:e] = True

        global_mask_index = (x == mask_id)
        global_mask_index[:, e:] = False
        x0, transfer_index = _get_transfer_index(
            out_full.logits, temperature, remasking, global_mask_index, x, num_transfer_tokens[:, 0],
        )
        x = torch.where(transfer_index, x0, x)

        for i in range(1, steps_per_block):
            if (x[:, s:e] == mask_id).sum() == 0:
                break
            logits_blk = model(
                x[:, s:e], past_key_values=past_key_values, use_cache=True,
                replace_position=replace_position,
            ).logits

            mask_blk = (x[:, s:e] == mask_id)
            x0_blk, transfer_idx_blk = _get_transfer_index(
                logits_blk, temperature, remasking, mask_blk, x[:, s:e], num_transfer_tokens[:, i],
            )
            blk_old = x[:, s:e]
            blk_new = torch.where(transfer_idx_blk, x0_blk, blk_old)
            x = torch.cat([x[:, :s], blk_new, x[:, e:]], dim=1)
            del logits_blk
            nfe += 1

    return x, nfe, past_key_values


GENERATE_FNS = {
    "prefix": generate_with_prefix_cache,
    "dual": generate_with_dual_cache,
}


# ===========================================================================
#  Runner
# ===========================================================================

class FastDLLMLladaRunner:
    def __init__(self, hf_id: str, dtype: torch.dtype, device: torch.device, cache_mode: str):
        assert cache_mode in GENERATE_FNS, cache_mode
        self.cache_mode = cache_mode
        self.generate_fn = GENERATE_FNS[cache_mode]

        self.model = LLaDAModelLM.from_pretrained(
            hf_id, trust_remote_code=True, torch_dtype=dtype,
        ).to(device).eval()
        self.device = device
        self.vocab_size = self.model.config.vocab_size

    def build_inputs(self, batch_size: int, in_len: int) -> torch.Tensor:
        return make_dummy_input_ids(batch_size, in_len, self.vocab_size, self.device)

    @torch.no_grad()
    def warmup(self, batch_size: int):
        prompt = self.build_inputs(batch_size, in_len=16)
        self.generate_fn(self.model, prompt, steps=8, gen_length=8, block_length=8, temperature=0.0)
        cuda_sync_and_collect()

    @torch.no_grad()
    def run_inference(
        self, batch_size: int, in_len: int, out_len: int, block_length: int, steps: int,
    ) -> Tuple[int, int]:
        """Returns (peak_bytes, end_alloc_bytes). end_alloc is sampled while
        x / prompt / past_key_values are all still referenced, so it
        captures weights + the live Fast-dLLM KV cache (same approach as
        LlamaRunner.run_inference_capture_kv in profile_memory.py)."""
        prompt = self.build_inputs(batch_size, in_len)
        cuda_sync_and_collect()
        reset_peak()

        x, _nfe, past_key_values = self.generate_fn(
            self.model, prompt, steps=steps, gen_length=out_len, block_length=block_length,
            temperature=0.0, remasking="low_confidence", mask_id=LLADA_MASK_ID,
        )

        torch.cuda.synchronize()
        peak = peak_alloc_bytes()
        end_alloc = cur_alloc_bytes()
        del x, prompt, past_key_values
        cuda_sync_and_collect()
        return peak, end_alloc


# ===========================================================================
#  Driver
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-mode", required=True, choices=list(GENERATE_FNS.keys()),
                   help="Which Fast-dLLM KV-cache strategy to profile.")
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
                   help="Cache block size. Default: out_len (single block).")
    p.add_argument("--steps", type=int, default=None,
                   help="Total denoising steps. Default: out_len.")

    p.add_argument("--no-torch-compile", action="store_true",
                   help="Patch out the @torch.compile'd attention kernel in "
                        "the vendored model with an eager equivalent. Useful "
                        "if sweeping many distinct shapes triggers excessive "
                        "recompilation; does not change the algorithm.")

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
    kv_bytes is now expected to be genuinely non-zero: Fast-dLLM's whole
    point is to keep a persistent KV cache across denoising steps instead of
    recomputing full attention every step."""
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
    model_tag = f"llada_fastdllm_{args.cache_mode}cache"

    print(f"[info] model={model_tag} hf_id={HF_ID} dtype={args.dtype} "
          f"device={args.device} batch_size={args.batch_size} "
          f"cache_mode={args.cache_mode}", flush=True)

    if args.no_torch_compile:
        import fastdllm_llada_model.modeling_llada as _mdl

        def _eager_sdpa(q, k, v, mask=None, attn_mask=None, dropout_p=0.0, is_causal=False):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
            )

        _mdl.scaled_dot_product_attention = _eager_sdpa
        print("[info] patched out torch.compile'd attention kernel (--no-torch-compile)", flush=True)

    # -------------------- Load model & snapshot weights --------------------
    cuda_sync_and_collect()
    pre_load_alloc = cur_alloc_bytes()

    runner = FastDLLMLladaRunner(HF_ID, dtype, device, args.cache_mode)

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
