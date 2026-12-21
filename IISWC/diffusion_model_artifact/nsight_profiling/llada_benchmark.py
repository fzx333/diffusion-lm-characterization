"""
LLaDA-8B-Base  –  Nsight Compute benchmark script
===================================================

Typical usage
-------------
# Dry-run to check everything loads correctly:
python llada_benchmark.py --batch_size 4 --prompt_len 128 --gen_length 128 --steps 64 --dry_run

# Roofline profile – single bare forward pass (recommended for roofline plots):
ncu --profile-from-start off \\
    --set full -o llada_roofline \\
    python llada_benchmark.py --batch_size 4 --prompt_len 128 --gen_length 128 --forward_only

# Full generate() profile:
ncu --profile-from-start off \\
    --set full -o llada_profile \\
    python llada_benchmark.py --batch_size 4 --prompt_len 128 --gen_length 128 --steps 64

Profiling is controlled via cudaProfilerStart/Stop in both modes:
  --forward_only  : gates a single bare model(...).logits call
  normal mode     : gates the entire generate() call

Arguments
---------
--batch_size    : number of sequences in the batch                  (default: 4)
--prompt_len    : number of tokens in each (dummy) prompt           (default: 128)
--gen_length    : number of tokens to generate                      (default: 128)
--block_length  : semi-AR block length (must divide gen_length)     (default: 128)
--steps         : total denoising steps (must divide by num_blocks) (default: 64)
--temperature   : Gumbel sampling temperature; 0 = greedy           (default: 0.0)
--cfg_scale     : classifier-free guidance scale; 0 = disabled      (default: 0.0)
--remasking     : 'low_confidence' or 'random'                      (default: low_confidence)
--warmup        : number of un-profiled warmup calls                (default: 1)
--dtype         : 'bfloat16' or 'float16' or 'float32'             (default: bfloat16)
--model_id      : HuggingFace model ID                              (default: GSAI-ML/LLaDA-8B-Base)
--forward_only  : skip generate(); profile a single bare forward pass for roofline analysis
--dry_run       : load model, run warmup only, then exit
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


# ---------------------------------------------------------------------------
# Gumbel / helper functions (unchanged from the official repo)
# ---------------------------------------------------------------------------

def add_gumbel_noise(logits, temperature):
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = (
        torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    )
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, : remainder[i]] += 1
    return num_transfer_tokens


# ---------------------------------------------------------------------------
# generate()
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate(
    model,
    prompt,
    attention_mask=None,
    steps=128,
    gen_length=128,
    block_length=128,
    temperature=0.0,
    cfg_scale=0.0,
    remasking="low_confidence",
    mask_id=126336,
):
    x = torch.full(
        (prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long
    ).to(model.device)
    x[:, : prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones(
                    (prompt.shape[0], gen_length),
                    dtype=attention_mask.dtype,
                    device=model.device,
                ),
            ],
            dim=-1,
        )

    prompt_index = x != mask_id

    assert gen_length % block_length == 0, "gen_length must be divisible by block_length"
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0, "steps must be divisible by num_blocks"
    steps_per_block = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = x[
            :,
            prompt.shape[1] + num_block * block_length : prompt.shape[1] + (num_block + 1) * block_length,
        ] == mask_id
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps_per_block)

        for i in range(steps_per_block):
            mask_index = x == mask_id

            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                attn_ = (
                    torch.cat([attention_mask, attention_mask], dim=0)
                    if attention_mask is not None
                    else None
                )
                logits = model(x_, attention_mask=attn_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x, attention_mask=attention_mask).logits

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(
                    torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1
                )
            elif remasking == "random":
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length :] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def build_dummy_batch(batch_size, prompt_len, pad_token_id, device):
    """Create a batch of identical fixed-length dummy sequences."""
    input_ids = torch.full(
        (batch_size, prompt_len), pad_token_id, dtype=torch.long, device=device
    )
    attention_mask = torch.ones(batch_size, prompt_len, dtype=torch.long, device=device)
    return input_ids, attention_mask


def run_generate(model, input_ids, attention_mask, args, profile=False):
    """Single generate() call – returns wall-clock seconds."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if profile:
        torch.cuda.cudart().cudaProfilerStart()
    out = generate(
        model,
        input_ids,
        attention_mask=attention_mask,
        steps=args.steps,
        gen_length=args.gen_length,
        block_length=args.block_length,
        temperature=args.temperature,
        cfg_scale=args.cfg_scale,
        remasking=args.remasking,
    )
    torch.cuda.synchronize()
    if profile:
        torch.cuda.cudart().cudaProfilerStop()

    elapsed = time.perf_counter() - t0
    return out, elapsed


@torch.no_grad()
def run_forward_only(model, input_ids, attention_mask, profile=False):
    """
    Single bare model forward pass with no generate() scaffolding.

    Set profile=True only for the single measured run (not warmup) to gate
    cudaProfilerStart/Stop. Warmup calls pass profile=False so the profiler
    does no work during warmup. Use with:
        ncu --profile-from-start off ...
    """
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if profile:
        torch.cuda.cudart().cudaProfilerStart()
    logits = model(input_ids, attention_mask=attention_mask).logits
    torch.cuda.synchronize()
    if profile:
        torch.cuda.cudart().cudaProfilerStop()

    elapsed = time.perf_counter() - t0
    return logits, elapsed


def main():
    parser = argparse.ArgumentParser(description="LLaDA-8B Nsight Compute benchmark")
    parser.add_argument("--model_id", default="GSAI-ML/LLaDA-8B-Base")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--prompt_len", type=int, default=128)
    parser.add_argument("--gen_length", type=int, default=128)
    parser.add_argument("--block_length", type=int, default=128)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--cfg_scale", type=float, default=0.0)
    parser.add_argument("--remasking", default="low_confidence", choices=["low_confidence", "random"])
    parser.add_argument("--warmup", type=int, default=1, help="Un-profiled warmup iterations")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--forward_only", action="store_true",
                        help="Profile a single bare forward pass (recommended for roofline plots)")
    parser.add_argument("--dry_run", action="store_true", help="Load + warmup only, then exit")
    args = parser.parse_args()

    # Validate divisibility early – only needed for full generate() mode
    if not args.forward_only:
        assert args.gen_length % args.block_length == 0, \
            f"gen_length ({args.gen_length}) must be divisible by block_length ({args.block_length})"
        num_blocks = args.gen_length // args.block_length
        assert args.steps % num_blocks == 0, \
            f"steps ({args.steps}) must be divisible by num_blocks ({num_blocks})"

    device = "cuda"
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    # ------------------------------------------------------------------
    # Model + tokenizer
    # ------------------------------------------------------------------
    print(f"[*] Loading {args.model_id} in {args.dtype} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"

    model = (
        AutoModel.from_pretrained(args.model_id, trust_remote_code=True, torch_dtype=torch_dtype)
        .to(device)
        .eval()
    )

    MASK_ID = 126336
    assert tokenizer.pad_token_id != MASK_ID, \
        "pad_token_id collides with mask_id – update the script to handle this"

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # ------------------------------------------------------------------
    # Build dummy batch
    # ------------------------------------------------------------------
    if args.forward_only:
        # Sequence length = prompt + generation region, matching mid-generation shape.
        # The generation region is filled with mask_id to reflect real conditions.
        seq_len = args.prompt_len + args.gen_length
        input_ids = torch.full(
            (args.batch_size, seq_len), MASK_ID, dtype=torch.long, device=device
        )
        input_ids[:, : args.prompt_len] = pad_id  # prompt region = pad tokens
        attention_mask = torch.ones(args.batch_size, seq_len, dtype=torch.long, device=device)
        print(
            f"[*] forward_only mode  -  batch_size={args.batch_size}  "
            f"seq_len={seq_len} (prompt={args.prompt_len} + gen={args.gen_length})",
            flush=True,
        )
    else:
        input_ids, attention_mask = build_dummy_batch(
            args.batch_size, args.prompt_len, pad_id, device
        )
        print(
            f"[*] Batch size={args.batch_size}  prompt_len={args.prompt_len}  "
            f"gen_length={args.gen_length}  block_length={args.block_length}  steps={args.steps}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Warmup  –  profiler is idle for both modes here
    # ------------------------------------------------------------------
    print(f"[*] Running {args.warmup} warmup iteration(s) ...", flush=True)
    for w in range(args.warmup):
        if args.forward_only:
            _, t = run_forward_only(model, input_ids, attention_mask, profile=False)
        else:
            _, t = run_generate(model, input_ids, attention_mask, args, profile=False)
        print(f"    warmup {w+1}/{args.warmup}: {t:.3f}s", flush=True)

    if args.dry_run:
        print("[*] --dry_run set, exiting after warmup.", flush=True)
        return

    # ------------------------------------------------------------------
    # Profiled run  –  profiler is active only here
    # ------------------------------------------------------------------
    if args.forward_only:
        print("[*] Starting profiled forward pass ...", flush=True)
        logits, elapsed = run_forward_only(model, input_ids, attention_mask, profile=True)
        seq_len = args.prompt_len + args.gen_length
        print(f"[*] Done.", flush=True)
        print(f"    Wall time    : {elapsed * 1000:.2f} ms", flush=True)
        print(f"    Input shape  : {input_ids.shape}  (batch={args.batch_size}, seq={seq_len})", flush=True)
        print(f"    Output shape : {logits.shape}", flush=True)
    else:
        print("[*] Starting profiled generate() ...", flush=True)
        out, elapsed = run_generate(model, input_ids, attention_mask, args, profile=True)
        tokens_generated = args.batch_size * args.gen_length
        throughput = tokens_generated / elapsed
        print(f"[*] Done.", flush=True)
        print(f"    Wall time       : {elapsed:.3f} s", flush=True)
        print(f"    Tokens generated: {tokens_generated}", flush=True)
        print(f"    Throughput      : {throughput:.1f} tok/s", flush=True)
        print(f"    Output shape    : {out.shape}", flush=True)


if __name__ == "__main__":
    main()