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
                        "Different blocks have different sequence lengths because "
                        "earlier blocks see a shorter prompt+generated prefix, while "
                        "later blocks see a longer one — so compute/memory "
                        "characteristics differ across blocks. "
                        "The script always captures the first diffusion step of the "
                        "target block (step choice is irrelevant since all steps in "
                        "a block see the same sequence length and tensor shapes).")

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
    Manually reimplement the outer block-diffusion loop so we can insert
    CUDA profiler markers around exactly the first forward pass of the
    target block.

    do_profile: whether to actually fire cudaProfilerStart/Stop this call.
      Callers pass False during warmup iterations and True only for the
      single measured iteration, ensuring the profiler is never armed
      during warmup.

    Block-aware tracking (why this is better than a flat call counter):
      LLaDA2.1 uses threshold-based early stopping, so the number of
      diffusion steps taken per block varies at runtime.  Rather than
      estimating an absolute call index up front (which would be wrong
      whenever an earlier block finishes in fewer steps than expected),
      we track the current block index directly in the generation loop
      and arm the profiler when we enter the target block.

    Per-block compute differences (recap):
      Block b receives a sequence of length:
          input_len + (b+1) * block_length
      because all b previously-decoded blocks are now part of the context.
      Attention cost scales with seq_len^2, so later blocks are
      substantially heavier.  Use --target-block to sweep across blocks.
    """
    input_ids, _ = build_dummy_input(
        tokenizer, args.batch_size, args.input_len, device
    )
    output_len   = args.output_len
    block_length = args.block_length
    num_blocks   = output_len // block_length

    enable_profiler = do_profile

    # State shared between the generation loop and the forward hooks.
    # Using a dict so closures can mutate the fields.
    state = {
        "current_block":    -1,   # set to block_idx at the top of each block loop
        "first_step_done":  False, # True after we've captured the first forward
        "profiler_started": False,
        "profiler_done":    False,
    }

    def pre_hook(module, inp):
        if state["profiler_done"] or not enable_profiler:
            return
        # Fire on the very first forward call once we've entered the target block.
        if state["current_block"] == args.target_block and not state["first_step_done"]:
            print(
                f"[profiler] cudaProfilerStart — block {args.target_block}, "
                f"first diffusion step  "
                f"(seq_len = {args.input_len + (args.target_block + 1) * block_length})",
                flush=True,
            )
            torch.cuda.cudart().cudaProfilerStart()
            state["profiler_started"] = True

    def post_hook(module, inp, out):
        if state["profiler_done"]:
            return
        if state["profiler_started"] and not state["first_step_done"]:
            torch.cuda.cudart().cudaProfilerStop()
            state["profiler_started"] = False
            state["first_step_done"]  = True
            state["profiler_done"]    = True
            print(
                f"[profiler] cudaProfilerStop  — captured 1 forward pass.",
                flush=True,
            )

    h_pre  = model.register_forward_pre_hook(pre_hook)
    h_post = model.register_forward_hook(post_hook)

    try:
        x, attn = build_masked_sequence(
            input_ids, output_len, mask_token_id, device
        )

        for block_idx in range(num_blocks):
            # ── Tell the hooks which block we are in ──────────────────────────
            state["current_block"] = block_idx

            block_start = args.input_len + block_idx * block_length
            block_end   = block_start + block_length

            num_masked = int((x[:, block_start:block_end] == mask_token_id)[0].sum())
            if num_masked == 0:
                continue

            schedule = get_steps_schedule(num_masked, num_masked)  # 1 token/step

            for step_idx in range(len(schedule)):
                # ── Forward pass (hooks fire here) ────────────────────────────
                with torch.no_grad():
                    logits = model(
                        input_ids=x,
                        attention_mask=attn,
                    ).logits  # (B, seq_len, vocab)

                # ── Greedy threshold unmask ───────────────────────────────────
                probs = torch.softmax(logits[:, block_start:block_end, :], dim=-1)
                confidence, pred_tokens = probs.max(dim=-1)  # (B, block_length)

                still_masked = (x[:, block_start:block_end] == mask_token_id)

                # Unmask all positions whose confidence exceeds the threshold
                unmask_above = still_masked & (confidence >= args.threshold)
                x[:, block_start:block_end][unmask_above] = pred_tokens[unmask_above]

                # If threshold alone didn't unmask enough, take the top-n
                # most-confident remaining masked positions
                still_masked = (x[:, block_start:block_end] == mask_token_id)
                n_to_unmask  = int(schedule[step_idx])
                remaining    = int(still_masked[0].sum())
                if remaining > 0 and n_to_unmask > 0:
                    conf_masked = confidence.clone()
                    conf_masked[~still_masked] = -1.0
                    _, top_idx = conf_masked.topk(min(n_to_unmask, remaining), dim=-1)
                    for b in range(args.batch_size):
                        x[b, block_start + top_idx[b]] = pred_tokens[b, top_idx[b]]

                # Early exit if block is fully decoded
                if (x[:, block_start:block_end] != mask_token_id).all():
                    break

            # After capturing the target block's first step we can stop early
            if enable_profiler and state["profiler_done"]:
                print(
                    f"[profiler] Exiting generation loop early — "
                    f"target block {args.target_block} captured.",
                    flush=True,
                )
                break

        if enable_profiler and not state["profiler_done"]:
            print(
                f"[profiler] Warning: profiler markers were never triggered. "
                f"This should not happen — please file a bug.",
                flush=True,
            )

    finally:
        h_pre.remove()
        h_post.remove()

    return x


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
        print(f"  target_block   : {args.target_block}  "
              f"(seq_len seen by model = {args.input_len + (args.target_block+1)*args.block_length})",
              flush=True)
        print(f"  captured step  : first diffusion step of target block", flush=True)
        print(flush=True)
        print("  NOTE: In block-diffusion, each block processes a different",
              flush=True)
        print("  sequence length:", flush=True)
        for b in range(num_blocks):
            seq_len = args.input_len + (b + 1) * args.block_length
            marker = "  <-- THIS BLOCK" if b == args.target_block else ""
            print(f"    block {b:3d}  seq_len = {seq_len}{marker}", flush=True)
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