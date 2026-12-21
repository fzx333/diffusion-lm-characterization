"""
Llama3-8B Inference Benchmark for Nsight Compute Profiling
===========================================================

Usage examples:

  # Profile the full inference (prefill + all decode steps)
  python llama3_profile.py --mode full --batch_size 4 --input_len 128 --output_len 32

  # Profile a single forward pass (one prefill step only)
  python llama3_profile.py --mode single_forward --batch_size 4 --input_len 128

  # Profile only the prefill phase
  python llama3_profile.py --mode prefill --batch_size 4 --input_len 128

  # Profile only one decode step (after prefill warms up the KV cache)
  python llama3_profile.py --mode decode --batch_size 4 --input_len 128

  # Larger batch / sequence
  python llama3_profile.py --mode decode --batch_size 8 --input_len 512 --output_len 64

Nsight Compute command (range profiling):
  ncu --target-processes all \
      --capture-range cudaProfilerApi \
      --capture-range-end repeat \
      -o profile_output \
      python llama3_profile.py --mode decode --batch_size 4 --input_len 128

Notes:
  - The model is loaded from "meta-llama/Meta-Llama-3-8B" on Hugging Face.
    Set HF_TOKEN env var or pass --hf_token if the repo requires authentication.
  - A warmup pass is always run before the profiling range to avoid
    capturing one-time CUDA initialization overhead.
  - Use --no_warmup to skip warmup (not recommended for Nsight profiling).
  - bf16 is used by default. Pass --dtype fp16 or --dtype fp32 to override.
"""

import argparse
import os
import time

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Llama3-8B Nsight Compute benchmark")

    parser.add_argument(
        "--model_id",
        type=str,
        default="meta-llama/Meta-Llama-3-8B",
        help="Hugging Face model ID (default: meta-llama/Meta-Llama-3-8B)",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=os.environ.get("HF_TOKEN", None),
        help="Hugging Face token (or set HF_TOKEN env var)",
    )

    # ------------------------------------------------------------------
    # Profiling mode
    # ------------------------------------------------------------------
    parser.add_argument(
        "--mode",
        type=str,
        choices=["full", "single_forward", "prefill", "decode"],
        default="decode",
        help=(
            "What to profile:\n"
            "  full           — entire generate() call (prefill + all decode steps)\n"
            "  single_forward — one raw model.forward() on the prompt tokens\n"
            "  prefill        — the prefill forward pass (builds KV cache)\n"
            "  decode         — one decode step (requires prior prefill)\n"
        ),
    )

    # ------------------------------------------------------------------
    # Sequence / batch dimensions
    # ------------------------------------------------------------------
    parser.add_argument(
        "--batch_size", type=int, default=1, help="Number of sequences in the batch"
    )
    parser.add_argument(
        "--input_len",
        type=int,
        default=128,
        help="Number of input tokens per sequence (prompt length)",
    )
    parser.add_argument(
        "--output_len",
        type=int,
        default=32,
        help="Number of new tokens to generate (only used in 'full' mode)",
    )
    parser.add_argument(
        "--decode_step_idx",
        type=int,
        default=0,
        help=(
            "Which decode step to profile (0-indexed, only used in 'decode' mode). "
            "Controls how many tokens have already been generated before the profiled step, "
            "i.e. KV cache length at profile time = input_len + decode_step_idx. "
            "0 = first decode step (shortest KV cache). "
            "Example: --input_len 1024 --decode_step_idx 1023 profiles the last decode step "
            "of a 1024-token generation, where attention spans 2047 tokens."
        ),
    )

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["fp16", "bf16", "fp32"],
        default="bf16",
        help="Model weight dtype",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (default: cuda)",
    )
    parser.add_argument(
        "--no_warmup",
        action="store_true",
        help="Skip warmup pass before profiling (not recommended)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Apply torch.compile to the model (experimental)",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def build_dummy_input_ids(batch_size: int, seq_len: int, vocab_size: int, device: str):
    """Random token IDs — avoids any real tokenizer dependency for dummy inputs."""
    return torch.randint(0, vocab_size, (batch_size, seq_len), device=device)


def load_model_and_tokenizer(args):
    print(f"[*] Loading tokenizer from {args.model_id} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, token=args.hf_token, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[*] Loading model in {args.dtype} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        token=args.hf_token,
        torch_dtype=DTYPE_MAP[args.dtype],
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()

    if args.compile:
        print("[*] Applying torch.compile ...", flush=True)
        model = torch.compile(model)

    return tokenizer, model


# ---------------------------------------------------------------------------
# Profiling range helpers
# ---------------------------------------------------------------------------

def profiler_start():
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()


def profiler_stop():
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


# ---------------------------------------------------------------------------
# Benchmark modes
# ---------------------------------------------------------------------------

def run_single_forward(model, input_ids, warmup: bool):
    """
    One raw model.forward() call — no KV cache, no generation loop.
    Useful for measuring per-layer compute on a fixed input shape.
    """
    with torch.no_grad():
        if warmup:
            print("[*] Warmup: single forward pass ...", flush=True)
            _ = model(input_ids=input_ids, use_cache=False)
            torch.cuda.synchronize()

        print("[*] Profiling: single forward pass ...", flush=True)
        profiler_start()
        _ = model(input_ids=input_ids, use_cache=False)
        profiler_stop()


def run_prefill(model, input_ids, warmup: bool):
    """
    Prefill phase: forward pass that builds and returns the KV cache.
    This is what happens at the start of every generation.
    """
    with torch.no_grad():
        if warmup:
            print("[*] Warmup: prefill ...", flush=True)
            _ = model(input_ids=input_ids, use_cache=True)
            torch.cuda.synchronize()

        print("[*] Profiling: prefill ...", flush=True)
        profiler_start()
        _ = model(input_ids=input_ids, use_cache=True)
        profiler_stop()


def build_kv_cache_at_step(model, input_ids, decode_step_idx: int):
    """
    Run prefill + decode_step_idx greedy decode steps (all outside the profiling
    window) to arrive at a KV cache of length input_len + decode_step_idx.
    Returns (past_key_values, next_token) ready for the profiled step.
    """
    input_len = input_ids.shape[1]
    total_kv_len = input_len + decode_step_idx
    print(
        f"[*] Building KV cache: prefill({input_len})"
        + (f" + {decode_step_idx} untracked decode steps" if decode_step_idx > 0 else "")
        + f" → KV cache length = {total_kv_len} (not profiled) ...",
        flush=True,
    )

    out = model(input_ids=input_ids, use_cache=True)
    past_key_values = out.past_key_values
    next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    for _ in range(decode_step_idx):
        out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
        past_key_values = out.past_key_values
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    return past_key_values, next_token


def run_decode_step(model, input_ids, decode_step_idx: int, warmup: bool):
    """
    Single decode step at a specific position in the generation.

    decode_step_idx controls the KV cache length at the time of profiling:
      - 0   → first decode step,  KV cache length = input_len
      - N   → (N+1)-th decode step, KV cache length = input_len + N

    This matters because the attention GEMV cost scales linearly with KV cache
    length, so step 0 and step N can have very different memory/compute profiles.
    """
    with torch.no_grad():
        past_key_values, next_token = build_kv_cache_at_step(
            model, input_ids, decode_step_idx
        )

        if warmup:
            print(
                f"[*] Warmup: decode step idx={decode_step_idx} ...", flush=True
            )
            _ = model(
                input_ids=next_token,
                past_key_values=past_key_values,
                use_cache=True,
            )
            torch.cuda.synchronize()
            # Rebuild KV cache at the same position for the actual profiling run
            past_key_values, next_token = build_kv_cache_at_step(
                model, input_ids, decode_step_idx
            )

        kv_len = input_ids.shape[1] + decode_step_idx
        print(
            f"[*] Profiling: decode step idx={decode_step_idx} "
            f"(KV cache length = {kv_len}) ...",
            flush=True,
        )
        profiler_start()
        _ = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
        )
        profiler_stop()


def run_full_generation(model, tokenizer, input_ids, output_len: int, warmup: bool):
    """
    Full generate() call: prefill + output_len decode steps.
    The profiling range covers the entire generation.
    """
    gen_kwargs = dict(
        input_ids=input_ids,
        max_new_tokens=output_len,
        do_sample=False,          # greedy — deterministic & faster
        pad_token_id=tokenizer.eos_token_id,
    )

    with torch.no_grad():
        if warmup:
            print("[*] Warmup: full generation ...", flush=True)
            _ = model.generate(**gen_kwargs)
            torch.cuda.synchronize()

        print(f"[*] Profiling: full generation ({output_len} new tokens) ...", flush=True)
        profiler_start()
        _ = model.generate(**gen_kwargs)
        profiler_stop()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print(
        f"\n{'='*60}\n"
        f"  Llama3-8B Nsight Compute Benchmark\n"
        f"  mode            : {args.mode}\n"
        f"  batch_size      : {args.batch_size}\n"
        f"  input_len       : {args.input_len}\n"
        f"  output_len      : {args.output_len}  (only used in 'full' mode)\n"
        f"  decode_step_idx : {args.decode_step_idx}  (only used in 'decode' mode)\n"
        f"  dtype           : {args.dtype}\n"
        f"  device          : {args.device}\n"
        f"{'='*60}\n",
        flush=True,
    )

    tokenizer, model = load_model_and_tokenizer(args)
    vocab_size = model.config.vocab_size

    # Build dummy input batch
    input_ids = build_dummy_input_ids(
        args.batch_size, args.input_len, vocab_size, args.device
    )

    warmup = not args.no_warmup

    t0 = time.perf_counter()

    if args.mode == "single_forward":
        run_single_forward(model, input_ids, warmup)

    elif args.mode == "prefill":
        run_prefill(model, input_ids, warmup)

    elif args.mode == "decode":
        run_decode_step(model, input_ids, args.decode_step_idx, warmup)

    elif args.mode == "full":
        run_full_generation(model, tokenizer, input_ids, args.output_len, warmup)

    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    elapsed = time.perf_counter() - t0
    print(f"\n[*] Done. Wall-clock time (including warmup): {elapsed:.3f}s", flush=True)
    print("[*] Profiling range ended — check your Nsight Compute output.\n", flush=True)


if __name__ == "__main__":
    main()