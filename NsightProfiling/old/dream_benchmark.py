"""
NSight Compute profiling benchmark for Dream-v0-Base-7B inference.

Usage examples:
  # Profile a single forward pass (one diffusion step):
  python dream7b_profile_bench.py --batch_size 4 --input_len 128 --output_len 256 --profile_mode single_step

  # Profile the entire diffusion inference loop:
  python dream7b_profile_bench.py --batch_size 4 --input_len 128 --output_len 256 --profile_mode full_inference

  # Run without any CUDA profiler ranges (just benchmark):
  python dream7b_profile_bench.py --batch_size 4 --input_len 128 --output_len 256 --profile_mode none

  # Control diffusion steps and other generation params:
  python dream7b_profile_bench.py --batch_size 2 --input_len 64 --output_len 128 --steps 128 --profile_mode full_inference

Typical NSight Compute invocation:
  ncu --target-processes all --profile-from-start no \
      -o dream_profile \
      python dream7b_profile_bench.py --profile_mode single_step --batch_size 1 --input_len 128 --output_len 128

Notes:
  - Requires: transformers==4.46.2, torch==2.5.1 (as recommended by Dream-org)
  - Model: Dream-org/Dream-v0-Base-7B (requires trust_remote_code=True)
  - Default dtype: bfloat16
  - Warmup runs are performed before profiling to avoid cold-start noise.
  - In 'single_step' mode, the profiler wraps exactly ONE forward pass of the
    underlying transformer (one diffusion denoising step).
  - In 'full_inference' mode, the profiler wraps the entire diffusion_generate call.
"""

import argparse
import contextlib
import time

import torch
from transformers import AutoModel, AutoTokenizer

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="NSight Compute profiling benchmark for Dream-v0-Base-7B"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="Dream-org/Dream-v0-Base-7B",
        help="HuggingFace model ID or local path (default: Dream-org/Dream-v0-Base-7B)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Number of sequences in the batch (default: 1)",
    )
    parser.add_argument(
        "--input_len",
        type=int,
        default=128,
        help="Number of prompt (input) tokens per sequence (default: 128)",
    )
    parser.add_argument(
        "--output_len",
        type=int,
        default=128,
        help="Number of tokens to generate per sequence (max_new_tokens) (default: 128)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=(
            "Number of diffusion denoising steps. "
            "Defaults to output_len (one token unmasked per step). "
            "Fewer steps = faster but lower quality."
        ),
    )
    parser.add_argument(
        "--profile_mode",
        type=str,
        choices=["single_step", "full_inference", "none"],
        default="single_step",
        help=(
            "Profiling scope:\n"
            "  single_step    – wrap exactly one transformer forward pass with cudaProfilerStart/Stop\n"
            "  full_inference – wrap the entire diffusion_generate call\n"
            "  none           – run without any CUDA profiler ranges (plain benchmark)"
        ),
    )
    parser.add_argument(
        "--warmup_runs",
        type=int,
        default=2,
        help="Number of warmup inference runs before profiling (default: 2)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 for greedy/deterministic)",
    )
    parser.add_argument(
        "--alg",
        type=str,
        default="entropy",
        choices=["maskgit_plus", "topk_margin", "entropy", "random"],
        help="Remasking strategy for diffusion sampling (default: entropy)",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p (nucleus) sampling probability (default: 0.95)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (default: cuda)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp32"],
        help="Model dtype (default: bf16)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Dtype helper
# ---------------------------------------------------------------------------

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


# ---------------------------------------------------------------------------
# Dummy prompt construction
# ---------------------------------------------------------------------------

def make_dummy_input_ids(
    batch_size: int,
    input_len: int,
    output_len: int,
    tokenizer,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build a batch of dummy input_ids of shape [batch_size, input_len + output_len].

    Layout per sequence:
      [BOS] [tok_1] ... [tok_{input_len-1}] [MASK] ... [MASK]
       <------- input_len tokens ----------> <-- output_len masks -->

    The mask tokens represent the region the model will denoise/generate.
    Returns (input_ids, attention_mask).
    """
    mask_id = tokenizer.mask_token_id
    bos_id  = tokenizer.bos_token_id
    eos_id  = tokenizer.eos_token_id

    if mask_id is None:
        raise ValueError(
            "Tokenizer does not have a mask_token_id. "
            "Make sure you loaded the correct Dream tokenizer with trust_remote_code=True."
        )

    # Fill prompt tokens with a repeating pattern of non-special token IDs.
    # We use token id 100 as a generic safe dummy token (well within vocab for
    # Qwen2.5-derived vocab of ~150k tokens).
    dummy_token_id = 100

    prompt_part = torch.full(
        (batch_size, input_len), fill_value=dummy_token_id, dtype=torch.long
    )
    # Overwrite first token with BOS for cleanliness
    if bos_id is not None:
        prompt_part[:, 0] = bos_id

    mask_part = torch.full(
        (batch_size, output_len), fill_value=mask_id, dtype=torch.long
    )

    input_ids = torch.cat([prompt_part, mask_part], dim=1).to(device)
    attention_mask = torch.ones_like(input_ids)

    return input_ids, attention_mask


# ---------------------------------------------------------------------------
# Single-step hook context manager
# ---------------------------------------------------------------------------

class _SingleStepProfilerHook:
    """
    Attaches cudaProfilerStart/Stop around exactly ONE full forward pass of
    the model, covering the entire compute graph for one diffusion step
    (embedding → all transformer layers → lm_head).

    Dream's diffusion_generate() is a clean Python denoising loop with no
    shape-probing pre-calls, so the first model.forward() invocation is
    always a genuine denoising step. Hooking the top-level model therefore
    gives us the full forward pass without any spurious extra kernels.

    Sequence of events:
      1. diffusion_generate() calls model.forward() for step 0
      2. pre-hook fires  → cudaProfilerStart (+ synchronize to flush any
                           preceding async work so NCU sees a clean boundary)
      3. full forward pass executes (all layers, all kernels)
      4. post-hook fires → cudaProfilerStop  (+ synchronize so NCU captures
                           the last kernel before the range closes)
      5. _done = True; all subsequent model.forward() calls in the loop
         pass through the hooks but are no-ops, so only step 0 is profiled.
    """

    def __init__(self, model: torch.nn.Module):
        self._model = model
        self._started = False
        self._done = False
        self._hooks = []

    def __enter__(self):
        print(
            f"[single_step] Hooking top-level {type(self._model).__name__}.forward() — "
            f"profiler will cover the full compute graph of the first denoising step.",
            flush=True,
        )
        pre_hook  = self._model.register_forward_pre_hook(self._pre_hook)
        post_hook = self._model.register_forward_hook(self._post_hook)
        self._hooks = [pre_hook, post_hook]
        return self

    def _pre_hook(self, module, args):
        if not self._started and not self._done:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            self._started = True

    def _post_hook(self, module, args, output):
        if self._started and not self._done:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            self._done = True

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks = []


# ---------------------------------------------------------------------------
# Main benchmark
# ---------------------------------------------------------------------------

def run_benchmark(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype  = DTYPE_MAP[args.dtype]

    # -----------------------------------------------------------------------
    # 1. Load model and tokenizer
    # -----------------------------------------------------------------------
    print(f"Loading tokenizer from: {args.model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True
    )

    print(f"Loading model from: {args.model_path} (dtype={args.dtype})", flush=True)
    model = AutoModel.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model = model.to(device).eval()
    print("Model loaded successfully.", flush=True)

    # -----------------------------------------------------------------------
    # 2. Build dummy inputs
    # -----------------------------------------------------------------------
    steps = args.steps if args.steps is not None else args.output_len

    print(
        f"\nBenchmark config:\n"
        f"  batch_size  = {args.batch_size}\n"
        f"  input_len   = {args.input_len}\n"
        f"  output_len  = {args.output_len}\n"
        f"  steps       = {steps}\n"
        f"  profile_mode= {args.profile_mode}\n"
        f"  dtype       = {args.dtype}\n"
        f"  temperature = {args.temperature}\n"
        f"  alg         = {args.alg}\n",
        flush=True,
    )

    input_ids, attention_mask = make_dummy_input_ids(
        batch_size=args.batch_size,
        input_len=args.input_len,
        output_len=args.output_len,
        tokenizer=tokenizer,
        device=device,
    )
    print(f"Input shape: {input_ids.shape}", flush=True)

    # Common kwargs for diffusion_generate
    gen_kwargs = dict(
        attention_mask=attention_mask,
        max_new_tokens=args.output_len,
        steps=steps,
        temperature=args.temperature,
        top_p=args.top_p,
        alg=args.alg,
        alg_temp=0.0,
        return_dict_in_generate=True,
        output_history=False,
    )

    # -----------------------------------------------------------------------
    # 3. Warmup runs (no profiling)
    # -----------------------------------------------------------------------
    if args.warmup_runs > 0:
        print(f"\nRunning {args.warmup_runs} warmup pass(es)...", flush=True)
        with torch.no_grad():
            for i in range(args.warmup_runs):
                ids_w, mask_w = make_dummy_input_ids(
                    args.batch_size, args.input_len, args.output_len, tokenizer, device
                )
                _ = model.diffusion_generate(ids_w, **{**gen_kwargs, "attention_mask": mask_w})
                torch.cuda.synchronize()
                print(f"  Warmup {i+1}/{args.warmup_runs} done.", flush=True)

    # -----------------------------------------------------------------------
    # 4. Profiled run
    # -----------------------------------------------------------------------
    print(f"\nStarting profiled run (profile_mode={args.profile_mode})...", flush=True)
    torch.cuda.synchronize()

    t0 = time.perf_counter()

    with torch.no_grad():

        if args.profile_mode == "full_inference":
            # --- Profile the entire diffusion_generate call ---
            torch.cuda.cudart().cudaProfilerStart()
            output = model.diffusion_generate(input_ids, **gen_kwargs)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()

        elif args.profile_mode == "single_step":
            # --- Profile exactly one transformer forward pass ---
            # The hook fires on the FIRST call to model.forward() and
            # immediately stops after that pass completes.
            with _SingleStepProfilerHook(model):
                output = model.diffusion_generate(input_ids, **gen_kwargs)
                torch.cuda.synchronize()

        else:  # profile_mode == "none"
            output = model.diffusion_generate(input_ids, **gen_kwargs)
            torch.cuda.synchronize()

    t1 = time.perf_counter()
    elapsed = t1 - t0

    # -----------------------------------------------------------------------
    # 5. Report
    # -----------------------------------------------------------------------
    total_new_tokens = args.batch_size * args.output_len
    throughput = total_new_tokens / elapsed

    print("\n--- Results ---", flush=True)
    print(f"  Elapsed time      : {elapsed:.4f} s", flush=True)
    print(f"  Total new tokens  : {total_new_tokens}", flush=True)
    print(f"  Throughput        : {throughput:.1f} tok/s", flush=True)

    # Decode first sequence as a sanity check
    sequences = output.sequences  # [batch, seq_len]
    first_seq = sequences[0][args.input_len:]  # strip prompt tokens
    decoded = tokenizer.decode(first_seq.tolist(), skip_special_tokens=True)
    print(f"\n  First generated sequence (first 200 chars):\n  {decoded[:200]!r}", flush=True)
    print("\nDone.", flush=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    run_benchmark(args)