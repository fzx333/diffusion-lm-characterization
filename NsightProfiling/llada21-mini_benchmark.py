"""
NSight Compute Profiling Benchmark for LLaDA2.1-mini
=====================================================

Usage examples:

  # Profile the first diffusion step of block 0 (shortest sequence)
  python llada21_nsight_bench.py --profile-mode single-step --target-block 0

  # Profile the first diffusion step of block 15 (longest sequence)
  python llada21_nsight_bench.py --profile-mode single-step --target-block 15

  # Profile the entire inference run
  python llada21_nsight_bench.py --profile-mode full-inference

  # Custom shape / block configuration
  python llada21_nsight_bench.py \
      --batch-size 4 --input-len 128 --output-len 1024 --block-length 64 \
      --profile-mode single-step --target-block 15

  # Dry-run (no CUDA profiler markers, just timing)
  python llada21_nsight_bench.py --no-profile --warmup 3 --iters 5

Run under NSight Compute:
  ncu --target-processes all -o profile_out \
      python llada21_nsight_bench.py --profile-mode single-step --target-block 0
"""

import argparse
import time
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ──────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="LLaDA2.1-mini NSight Compute benchmark")

    # Model
    p.add_argument("--model-path", type=str, default="inclusionAI/LLaDA2.1-mini",
                   help="HuggingFace model id or local path")

    # Shape
    p.add_argument("--batch-size",  type=int, default=1,
                   help="Batch size (number of sequences)")
    p.add_argument("--input-len",   type=int, default=128,
                   help="Number of prompt tokens per sequence (dummy prompt)")
    p.add_argument("--output-len",  type=int, default=512,
                   help="Number of tokens to generate (gen_length)")
    p.add_argument("--block-length", type=int, default=32,
                   help="Block length for block-diffusion decoding. "
                        "output-len must be divisible by block-length.")

    # Diffusion / generation knobs
    p.add_argument("--threshold",          type=float, default=0.5,
                   help="Denoising threshold (Speed Mode default)")
    p.add_argument("--editing-threshold",  type=float, default=0.0,
                   help="Editing threshold (Speed Mode default)")
    p.add_argument("--temperature",        type=float, default=0.0)
    p.add_argument("--max-post-steps",     type=int,   default=16)

    # Profiling mode
    p.add_argument("--profile-mode", type=str, default="single-step",
                   choices=["single-step", "full-inference", "none"],
                   help="'single-step': wrap the first forward pass of the chosen "
                        "block with CUDA profiler markers. "
                        "'full-inference': wrap the entire model.generate() call. "
                        "'none': no CUDA profiler markers (pure timing).")
    p.add_argument("--target-block", type=int, default=0,
                   help="Which block index (0-based) to profile in 'single-step' mode. "
                        "Uses KV-cache: prompt + committed blocks (0..target-1) are "
                        "cached; only the target block's block_length tokens are passed "
                        "as the query, so M = block_length for every GEMM regardless of "
                        "which block is chosen. The KV-cache length (N in attention) "
                        "grows with the block index: N = input_len + target * block_length. "
                        "Profile the last block for the steady-state worst-case.")

    # Warmup / repeat for timing (no-profile path)
    p.add_argument("--warmup", type=int, default=1,
                   help="Number of warmup iterations before timing")
    p.add_argument("--iters",  type=int, default=1,
                   help="Number of measured iterations")

    p.add_argument("--no-profile", action="store_true",
                   help="Disable CUDA profiler markers entirely (pure timing mode)")

    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Helper: build a dummy token batch of fixed prompt length
# ──────────────────────────────────────────────────────────────────────────────

def build_dummy_input(tokenizer, batch_size: int, input_len: int, device):
    """
    Build a batch of token ids with exactly `input_len` tokens per sequence.
    We use the tokenizer's BOS / pad token so the token ids are in-vocabulary.
    The exact content does not matter for profiling purposes.
    """
    bos = tokenizer.bos_token_id or tokenizer.eos_token_id or 1
    # Repeat a single in-vocabulary token to fill the desired length.
    input_ids = torch.full(
        (batch_size, input_len), bos, dtype=torch.long, device=device
    )
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


# ──────────────────────────────────────────────────────────────────────────────
# Main profiling logic (single-step mode using a block-aware generate loop)
# ──────────────────────────────────────────────────────────────────────────────

def build_masked_sequence(input_ids, output_len, mask_token_id, device):
    """
    Construct the initial fully-masked response appended to the prompt,
    mirroring LLaDA's generate() initialisation.
    """
    B, L = input_ids.shape
    mask_part = torch.full((B, output_len), mask_token_id,
                           dtype=torch.long, device=device)
    x = torch.cat([input_ids, mask_part], dim=1)
    attn = torch.ones((B, L + output_len), dtype=torch.long, device=device)
    return x, attn


def get_steps_schedule(num_masked: int, total_steps: int) -> torch.Tensor:
    """
    Distribute `total_steps` unmasking steps across `num_masked` positions.
    Mirrors LLaDA's get_num_transfer_tokens utility.
    """
    base  = total_steps // num_masked
    extra = total_steps  % num_masked
    schedule = torch.full((num_masked,), base, dtype=torch.long)
    schedule[:extra] += 1
    return schedule


def run_single_step_profiling(
    model, tokenizer, args, device, mask_token_id: int,
    do_profile: bool = False,
):
    """
    Profile one forward pass of the target block using KV-cache.

    With KV-cache the GEMM M-dimension equals block_length for every layer
    (attention projections, dense FFN, and MoE expert kernels), regardless
    of how much context has been accumulated.  Without KV-cache, M equals
    the full sequence length (input_len + output_len), masking the effect of
    block_length on compute efficiency.

    Execution sequence
    ------------------
    1. Prefill: run a single forward pass over the prompt (input_len tokens)
       with use_cache=True.  K/V tensors for those positions are returned as
       past_key_values.
    2. Commit previous blocks: pass the tokens for blocks 0..target_block-1
       (target_block * block_length tokens) in one forward call, appending
       their K/V to the cache.  Dummy non-mask tokens are used because actual
       token values do not affect tensor shapes or kernel tile choices.
    3. Profile: pass only the target block's block_length masked tokens as the
       new input, supplying the accumulated past_key_values.  This is the only
       forward call wrapped with CUDA profiler markers.

    After step 3 the model sees:
        query length (M) = block_length
        KV-cache length  = input_len + target_block * block_length

    do_profile: when False (warmup) the CUDA profiler markers are skipped.
    """
    input_ids, _ = build_dummy_input(
        tokenizer, args.batch_size, args.input_len, device
    )
    block_length = args.block_length
    target_block = args.target_block
    kv_len       = args.input_len + target_block * block_length

    # ── 1. Prefill prompt ─────────────────────────────────────────────────────
    with torch.no_grad():
        prefill_out = model(input_ids=input_ids, use_cache=True)
    past_kv = prefill_out.past_key_values

    # ── 2. Commit blocks 0 .. target_block-1 into the KV-cache ───────────────
    if target_block > 0:
        bos = int(input_ids[0, 0])
        committed_ids = torch.full(
            (args.batch_size, target_block * block_length),
            bos, dtype=torch.long, device=device,
        )
        with torch.no_grad():
            commit_out = model(
                input_ids=committed_ids,
                past_key_values=past_kv,
                use_cache=True,
            )
        past_kv = commit_out.past_key_values

    # ── 3. Profile one forward pass of the target block ───────────────────────
    block_ids = torch.full(
        (args.batch_size, block_length), mask_token_id, dtype=torch.long, device=device
    )

    if do_profile:
        print(
            f"[profiler] cudaProfilerStart — block {target_block}, "
            f"kv_cache_len = {kv_len}, query_len (M) = {block_length}",
            flush=True,
        )
        torch.cuda.cudart().cudaProfilerStart()

    with torch.no_grad():
        _ = model(
            input_ids=block_ids,
            past_key_values=past_kv,
            use_cache=True,
        )

    if do_profile:
        torch.cuda.cudart().cudaProfilerStop()
        print("[profiler] cudaProfilerStop — captured 1 forward pass.", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# Full-inference profiling: use model.generate() directly
# ──────────────────────────────────────────────────────────────────────────────

def run_full_inference_profiling(model, tokenizer, args, device, do_profile: bool = False):
    input_ids, _ = build_dummy_input(
        tokenizer, args.batch_size, args.input_len, device
    )

    if do_profile:
        print("[profiler] cudaProfilerStart — full inference", flush=True)
        torch.cuda.cudart().cudaProfilerStart()

    with torch.no_grad():
        out = model.generate(
            inputs=input_ids,
            eos_early_stop=True,
            gen_length=args.output_len,
            block_length=args.block_length,
            threshold=args.threshold,
            editing_threshold=args.editing_threshold,
            temperature=args.temperature,
        )

    if do_profile:
        torch.cuda.cudart().cudaProfilerStop()
        print("[profiler] cudaProfilerStop  — full inference", flush=True)

    return out


# ──────────────────────────────────────────────────────────────────────────────
# Timing helper
# ──────────────────────────────────────────────────────────────────────────────

def timed_run(warmup_fn, measure_fn, warmup: int, iters: int, label: str):
    """
    warmup_fn : called `warmup` times with profiler disabled — GPU warm-up only.
    measure_fn: called `iters` times with profiler enabled on each call.
                For NSight Compute profiling you typically want iters=1.
    """
    print(f"\n[timing] Warming up ({warmup} iter(s)) for: {label}", flush=True)
    for _ in range(warmup):
        warmup_fn()
        torch.cuda.synchronize()

    print(f"[timing] Measuring ({iters} iter(s)) for: {label}", flush=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        measure_fn()
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    avg_ms = elapsed / iters * 1000
    print(f"[timing] Average latency: {avg_ms:.2f} ms  ({label})", flush=True)
    return avg_ms


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # ── Validate args ─────────────────────────────────────────────────────────
    if args.output_len % args.block_length != 0:
        print(
            f"[error] output-len ({args.output_len}) must be divisible by "
            f"block-length ({args.block_length}).",
            flush=True,
        )
        sys.exit(1)

    num_blocks = args.output_len // args.block_length
    if args.target_block >= num_blocks:
        print(
            f"[error] --target-block {args.target_block} is out of range; "
            f"with output-len={args.output_len} and block-length={args.block_length} "
            f"there are only {num_blocks} blocks (0..{num_blocks-1}).",
            flush=True,
        )
        sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("[warning] CUDA not available — CUDA profiler markers will be no-ops.",
              flush=True)

    # ── Print config ──────────────────────────────────────────────────────────
    print("=" * 70, flush=True)
    print("LLaDA2.1-mini NSight Compute Benchmark", flush=True)
    print("=" * 70, flush=True)
    print(f"  model          : {args.model_path}", flush=True)
    print(f"  batch_size     : {args.batch_size}", flush=True)
    print(f"  input_len      : {args.input_len}", flush=True)
    print(f"  output_len     : {args.output_len}", flush=True)
    print(f"  block_length   : {args.block_length}", flush=True)
    print(f"  num_blocks     : {num_blocks}", flush=True)
    print(f"  profile_mode   : {args.profile_mode}", flush=True)
    if args.profile_mode == "single-step":
        kv_len_target = args.input_len + args.target_block * args.block_length
        print(f"  target_block   : {args.target_block}  "
              f"(kv_cache_len = {kv_len_target}, query_len M = {args.block_length})",
              flush=True)
        print(f"  captured step  : single forward pass of target block (KV-cache mode)",
              flush=True)
        print(flush=True)
        print("  NOTE: KV-cache is used — M = block_length for every block.",
              flush=True)
        print("  KV-cache length grows with block index:", flush=True)
        for b in range(num_blocks):
            kv_len = args.input_len + b * args.block_length
            marker = "  <-- THIS BLOCK" if b == args.target_block else ""
            print(f"    block {b:3d}  kv_cache_len = {kv_len:5d}, M = {args.block_length}{marker}",
                  flush=True)
        print(flush=True)
        print("  Use --target-block <N> to profile a different block.",
              flush=True)
    print("=" * 70, flush=True)

    # ── Load model ────────────────────────────────────────────────────────────
    print("\n[setup] Loading tokenizer …", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True
    )

    print("[setup] Loading model (bf16) …", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    print("[setup] Model loaded.", flush=True)

    # Determine mask token id (LLaDA uses a special [MASK] token)
    # Prefer the model config attribute; fall back to tokenizer lookup.
    mask_token_id = getattr(model.config, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = tokenizer.convert_tokens_to_ids("[MASK]")
    if mask_token_id is None or mask_token_id == tokenizer.unk_token_id:
        # Last resort: use the value known from LLaDA-8B (126336) or look it up
        mask_token_id = getattr(tokenizer, "mask_token_id", 126336)
    print(f"[setup] mask_token_id = {mask_token_id}", flush=True)

    enable_profiler = not args.no_profile and args.profile_mode != "none"

    # ── Run benchmark ─────────────────────────────────────────────────────────
    if args.profile_mode == "single-step":
        print(
            f"\n[run] Profiling mode: single-step "
            f"(block={args.target_block}, first step)",
            flush=True,
        )

        def warmup_fn():
            return run_single_step_profiling(
                model, tokenizer, args, device, mask_token_id,
                do_profile=False,
            )

        def measure_fn():
            return run_single_step_profiling(
                model, tokenizer, args, device, mask_token_id,
                do_profile=enable_profiler,
            )

        timed_run(warmup_fn, measure_fn, warmup=args.warmup, iters=args.iters,
                  label=f"single-step (block {args.target_block}, first step)")

    elif args.profile_mode == "full-inference":
        print("\n[run] Profiling mode: full-inference", flush=True)

        def warmup_fn():
            return run_full_inference_profiling(
                model, tokenizer, args, device, do_profile=False
            )

        def measure_fn():
            return run_full_inference_profiling(
                model, tokenizer, args, device, do_profile=enable_profiler
            )

        timed_run(warmup_fn, measure_fn, warmup=args.warmup, iters=args.iters,
                  label="full-inference")

    else:  # "none"
        print("\n[run] Profiling mode: none (timing only)", flush=True)

        def warmup_fn():
            return run_full_inference_profiling(
                model, tokenizer, args, device, do_profile=False
            )

        timed_run(warmup_fn, warmup_fn, warmup=args.warmup, iters=args.iters,
                  label="full-inference (no markers)")

    print("\n[done] Benchmark complete.", flush=True)


if __name__ == "__main__":
    main()