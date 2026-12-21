#!/usr/bin/env python3
"""
benchmark.py — Inference latency / throughput / GPU-utilization benchmarking
for diffusion vs autoregressive language models.

Supports four models, one per run:
  * llama3-8b          (meta-llama/Meta-Llama-3-8B)              — autoregressive
  * llada-8b           (GSAI-ML/LLaDA-8B-Base)                   — diffusion (custom generate)
  * dream-7b           (Dream-org/Dream-v0-Base-7B)              — diffusion
  * llada2.1-mini      (inclusionAI/LLaDA2.1-mini)               — diffusion (threshold-based)

Sweep modes (one at a time):
  --sweep batch        — sweep --batch-sizes at fixed --in-len / --out-len
  --sweep seqlen       — sweep --io-pairs (each "in,out") at fixed --batch-size

For every (config) the script:
  1. allocates synthetic prompts of the requested input length,
  2. runs --warmup untimed iterations,
  3. runs --iters timed iterations, each bracketed by torch.cuda.synchronize(),
  4. samples GPU utilization and memory in a background thread,
  5. writes one CSV row per configuration.

Output: results_<model>_<sweep>_<timestamp>.csv

Notes
-----
* The LLaDA-8B custom `generate()` is reproduced inline (see llada_generate
  below) from https://github.com/ML-GSAI/LLaDA/blob/main/generate.py and
  extended to accept batched prompts of shape (B, L). It is gated by
  @torch.no_grad().
* LLaDA2.1-mini's `model.generate()` is *threshold-driven* (no `steps` arg);
  the --steps flag is therefore ignored for that model and a note is written
  to the CSV.
* All models are loaded in bf16 by default, on a single CUDA device.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import threading
import time
from dataclasses import dataclass, asdict
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# GPU utilization sampler (NVML)
# ---------------------------------------------------------------------------

class GPUSampler:
    """Background thread that samples GPU util / memory while a timer is open.

    Uses pynvml (ships with the NVIDIA driver). We poll on a short interval and
    average / take the max across the timed window.
    """

    def __init__(self, device_index: int = 0, poll_hz: float = 50.0):
        self.device_index = device_index
        self.interval = 1.0 / poll_hz
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.util_samples: List[float] = []
        self.mem_used_samples: List[float] = []   # bytes
        self.nvml_ok = False
        self._handle = None
        try:
            import pynvml  # type: ignore
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self.nvml_ok = True
        except Exception as e:
            print(f"[warn] pynvml unavailable, GPU util will not be sampled: {e}",
                  flush=True)

    def _loop(self):
        pynvml = self._pynvml
        while not self._stop.is_set():
            try:
                u = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                m = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                self.util_samples.append(float(u.gpu))
                self.mem_used_samples.append(float(m.used))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        if not self.nvml_ok:
            return
        self.util_samples = []
        self.mem_used_samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> Tuple[float, float, float, float, int]:
        """Return (avg_util, peak_util, avg_mem_GB, peak_mem_GB, n_samples)."""
        if not self.nvml_ok or self._thread is None:
            return (float("nan"), float("nan"), float("nan"), float("nan"), 0)
        self._stop.set()
        self._thread.join()
        if not self.util_samples:
            return (float("nan"), float("nan"), float("nan"), float("nan"), 0)
        avg_u = float(np.mean(self.util_samples))
        peak_u = float(np.max(self.util_samples))
        avg_m = float(np.mean(self.mem_used_samples)) / (1024 ** 3)
        peak_m = float(np.max(self.mem_used_samples)) / (1024 ** 3)
        return avg_u, peak_u, avg_m, peak_m, len(self.util_samples)

    def shutdown(self):
        if self.nvml_ok:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# LLaDA-8B custom generate (batched, no_grad)
# Adapted from https://github.com/ML-GSAI/LLaDA/blob/main/generate.py
# ---------------------------------------------------------------------------

def _add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def _get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    out = torch.zeros(mask_num.size(0), steps,
                      device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        out[i, : remainder[i]] += 1
    return out


@torch.no_grad()
def llada_generate(
    model,
    prompt: torch.Tensor,        # (B, L)
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = 126336,
) -> torch.Tensor:
    """Batched LLaDA generate. Returns full sequence of shape (B, L+gen_length)."""
    assert gen_length % block_length == 0, \
        f"gen_length ({gen_length}) must be divisible by block_length ({block_length})"
    num_blocks = gen_length // block_length
    assert steps % num_blocks == 0, \
        f"steps ({steps}) must be divisible by num_blocks ({num_blocks})"
    steps_per_block = steps // num_blocks

    B, L = prompt.shape
    device = prompt.device
    x = torch.full((B, L + gen_length), mask_id, dtype=torch.long, device=device)
    x[:, :L] = prompt
    prompt_index = (x != mask_id)

    for nb in range(num_blocks):
        s = L + nb * block_length
        e = L + (nb + 1) * block_length
        block_mask_index = (x[:, s:e] == mask_id)
        n_xfer = _get_num_transfer_tokens(block_mask_index, steps_per_block)
        for i in range(steps_per_block):
            mask_index = (x == mask_id)
            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = _add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1)).squeeze(-1)
            elif remasking == "random":
                x0_p = torch.rand_like(x0, dtype=torch.float64)
            else:
                raise ValueError(f"Unknown remasking strategy: {remasking}")

            x0_p[:, e:] = -np.inf  # don't unmask future blocks yet
            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, torch.tensor(-np.inf, device=device))

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=device)
            for j in range(B):
                k = int(n_xfer[j, i].item())
                if k > 0:
                    _, idx = torch.topk(confidence[j], k=k)
                    transfer_index[j, idx] = True
            x[transfer_index] = x0[transfer_index]

    return x


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

@dataclass
class ModelEntry:
    key: str
    hf_id: str
    family: str               # "ar" or "diffusion"
    loader: str               # "causal" or "auto"
    needs_block_size: bool
    uses_steps: bool          # whether --steps applies
    notes: str = ""

MODELS = {
    "llama3-8b": ModelEntry(
        key="llama3-8b",
        hf_id="meta-llama/Meta-Llama-3-8B",
        family="ar",
        loader="causal",
        needs_block_size=False,
        uses_steps=False,
        notes="autoregressive baseline; greedy decode",
    ),
    "llada-8b": ModelEntry(
        key="llada-8b",
        hf_id="GSAI-ML/LLaDA-8B-Base",
        family="diffusion",
        loader="auto",
        needs_block_size=True,
        uses_steps=True,
        notes="custom generate from ML-GSAI/LLaDA repo (reproduced inline)",
    ),
    "dream-7b": ModelEntry(
        key="dream-7b",
        hf_id="Dream-org/Dream-v0-Base-7B",
        family="diffusion",
        loader="auto",
        needs_block_size=False,
        uses_steps=True,
        notes="model.diffusion_generate(steps=...)",
    ),
    "llada2.1-mini": ModelEntry(
        key="llada2.1-mini",
        hf_id="inclusionAI/LLaDA2.1-mini",
        family="diffusion",
        loader="causal",
        needs_block_size=True,
        uses_steps=False,  # uses confidence threshold, not fixed steps
        notes="threshold-based (eos_early_stop disabled for benchmarking)",
    ),
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(entry: ModelEntry, dtype: torch.dtype, device: str):
    print(f"[load] {entry.hf_id} (dtype={dtype}, device={device})", flush=True)
    tok = AutoTokenizer.from_pretrained(entry.hf_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        # AR generation in batches needs a pad token; reuse eos
        tok.pad_token = tok.eos_token

    if entry.loader == "causal":
        model = AutoModelForCausalLM.from_pretrained(
            entry.hf_id,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
    else:
        model = AutoModel.from_pretrained(
            entry.hf_id,
            torch_dtype=dtype,
            trust_remote_code=True,
        )

    model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()

    return model, tok


# ---------------------------------------------------------------------------
# Synthetic prompt generation
# ---------------------------------------------------------------------------

def make_dummy_prompt(tokenizer, batch_size: int, in_len: int, device: str
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build a (batch, in_len) tensor of valid token IDs plus an attention mask.

    We pick IDs uniformly from [0, vocab_size) and then clamp away the most
    common special-token slots (pad, eos, bos, unk, mask) to avoid pathological
    early-stops. Content doesn't matter for timing — only shape does.
    """
    vocab_size = getattr(tokenizer, "vocab_size", None)
    if vocab_size is None or vocab_size <= 0:
        vocab_size = len(tokenizer)
    # leave generous headroom for unknown special-token IDs (e.g. LLaDA mask=126336)
    safe_high = max(1024, min(vocab_size, 50000))
    rng = np.random.default_rng(0)
    ids = rng.integers(low=10, high=safe_high, size=(batch_size, in_len), dtype=np.int64)

    bad_ids = set()
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id", "unk_token_id"):
        v = getattr(tokenizer, attr, None)
        if isinstance(v, int):
            bad_ids.add(v)
    for v in list(bad_ids):
        ids[ids == v] = (v + 1) % safe_high

    input_ids = torch.from_numpy(ids).to(device)
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    return input_ids, attention_mask


# ---------------------------------------------------------------------------
# Per-model generation closures
# ---------------------------------------------------------------------------

def build_generate_fn(entry: ModelEntry, model, tokenizer, args
                      ) -> Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]:
    """Return a callable f(input_ids, attention_mask, out_len) -> output_ids."""

    if entry.key == "llama3-8b":
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id

        @torch.no_grad()
        def _gen(input_ids, attention_mask, out_len):
            return model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=out_len,
                min_new_tokens=out_len,        # force exact out_len for fair timing
                do_sample=False,
                temperature=1.0,
                num_beams=1,
                use_cache=True,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        return _gen

    if entry.key == "llada-8b":
        # default block_length = out_len -> single block; default steps = out_len
        block_size = args.block_size
        steps = args.steps

        @torch.no_grad()
        def _gen(input_ids, attention_mask, out_len):
            bs = block_size if block_size is not None else out_len
            st = steps if steps is not None else out_len
            return llada_generate(
                model,
                prompt=input_ids,
                steps=st,
                gen_length=out_len,
                block_length=bs,
                temperature=args.temperature,
                cfg_scale=0.0,
                remasking="low_confidence",
                mask_id=126336,
            )
        return _gen

    if entry.key == "dream-7b":
        steps = args.steps

        @torch.no_grad()
        def _gen(input_ids, attention_mask, out_len):
            st = steps if steps is not None else out_len
            out = model.diffusion_generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=out_len,
                steps=st,
                temperature=args.temperature,
                top_p=0.95,
                alg="entropy",
                alg_temp=0.0,
                output_history=False,
                return_dict_in_generate=False,
            )
            return out
        return _gen

    if entry.key == "llada2.1-mini":
        # block_size default 32 (per model card)
        block_size = args.block_size if args.block_size is not None else 32

        # The model's generate() hardcodes batch_size=1 internally (all indexing
        # uses [0]). For bs>1 we loop over samples sequentially so timing is
        # still meaningful (sequential throughput, not parallel).
        @torch.no_grad()
        def _gen(input_ids, attention_mask, out_len):
            bs = input_ids.shape[0]
            if bs == 1:
                out = model.generate(
                    inputs=input_ids,
                    eos_early_stop=False,
                    gen_length=out_len,
                    block_length=block_size,
                    threshold=0.5,
                    editing_threshold=0.0,
                    temperature=args.temperature,
                )
                return torch.cat([input_ids, out], dim=1)
            outputs = []
            for i in range(bs):
                out = model.generate(
                    inputs=input_ids[i : i + 1],
                    eos_early_stop=False,
                    gen_length=out_len,
                    block_length=block_size,
                    threshold=0.5,
                    editing_threshold=0.0,
                    temperature=args.temperature,
                )
                outputs.append(torch.cat([input_ids[i : i + 1], out], dim=1))
            max_len = max(o.shape[1] for o in outputs)
            padded = [
                torch.nn.functional.pad(o, (0, max_len - o.shape[1]), value=0)
                for o in outputs
            ]
            return torch.cat(padded, dim=0)
        return _gen

    raise ValueError(f"Unknown model key: {entry.key}")


# ---------------------------------------------------------------------------
# Single (batch_size, in_len, out_len) measurement
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    model: str
    family: str
    batch_size: int
    in_len: int
    out_len: int
    block_size: Optional[int]
    steps: Optional[int]
    iters: int
    warmup: int
    realized_out_len_mean: float
    latency_mean_s: float
    latency_std_s: float
    latency_p50_s: float
    latency_p90_s: float
    tokens_per_sec_per_sample: float
    tokens_per_sec_total: float
    samples_per_sec: float
    avg_gpu_util_pct: float
    peak_gpu_util_pct: float
    avg_gpu_mem_gb: float
    peak_gpu_mem_gb: float
    nvml_samples: int
    timestamp: str
    notes: str


def time_one_config(
    entry: ModelEntry,
    gen_fn: Callable,
    tokenizer,
    args,
    batch_size: int,
    in_len: int,
    out_len: int,
    sampler: GPUSampler,
) -> RunResult:
    print(f"[run] model={entry.key} bs={batch_size} in={in_len} out={out_len} "
          f"warmup={args.warmup} iters={args.iters}", flush=True)

    device = "cuda"
    input_ids, attention_mask = make_dummy_prompt(tokenizer, batch_size, in_len, device)

    # ---- warmup ----
    for w in range(args.warmup):
        torch.cuda.synchronize()
        _ = gen_fn(input_ids, attention_mask, out_len)
        torch.cuda.synchronize()
        print(f"[warmup {w + 1}/{args.warmup}] done", flush=True)

    # reset peak memory just before measurement
    torch.cuda.reset_peak_memory_stats()

    # ---- timed iterations ----
    latencies: List[float] = []
    realized_lens: List[float] = []

    sampler.start()
    for i in range(args.iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = gen_fn(input_ids, attention_mask, out_len)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        latencies.append(t1 - t0)

        # realized output length: total length minus prompt length
        try:
            total_len = out.shape[1]
            realized_lens.append(float(total_len - in_len))
        except Exception:
            realized_lens.append(float(out_len))
        print(f"[iter {i + 1}/{args.iters}] {latencies[-1] * 1000:.2f} ms", flush=True)

    avg_u, peak_u, avg_m, peak_m, n_smp = sampler.stop()

    lat_mean = float(np.mean(latencies))
    lat_std  = float(np.std(latencies))
    lat_p50  = float(np.percentile(latencies, 50))
    lat_p90  = float(np.percentile(latencies, 90))
    realized_mean = float(np.mean(realized_lens)) if realized_lens else float(out_len)

    tps_per_sample = realized_mean / lat_mean if lat_mean > 0 else float("nan")
    tps_total = tps_per_sample * batch_size
    sps = batch_size / lat_mean if lat_mean > 0 else float("nan")

    # block / steps reported in CSV reflect what was actually used
    bs_reported: Optional[int] = None
    steps_reported: Optional[int] = None
    if entry.key == "llada-8b":
        bs_reported = args.block_size if args.block_size is not None else out_len
        steps_reported = args.steps if args.steps is not None else out_len
    elif entry.key == "llada2.1-mini":
        bs_reported = args.block_size if args.block_size is not None else 32
        steps_reported = None  # threshold-based
    elif entry.key == "dream-7b":
        steps_reported = args.steps if args.steps is not None else out_len

    note = entry.notes
    if entry.key == "llada2.1-mini" and args.steps is not None:
        note += " | --steps ignored (threshold-based generation)"
    if entry.key == "llada2.1-mini" and batch_size > 1:
        note += " | bs>1 ran sequentially (model.generate hardcoded to bs=1)"

    return RunResult(
        model=entry.key,
        family=entry.family,
        batch_size=batch_size,
        in_len=in_len,
        out_len=out_len,
        block_size=bs_reported,
        steps=steps_reported,
        iters=args.iters,
        warmup=args.warmup,
        realized_out_len_mean=realized_mean,
        latency_mean_s=lat_mean,
        latency_std_s=lat_std,
        latency_p50_s=lat_p50,
        latency_p90_s=lat_p90,
        tokens_per_sec_per_sample=tps_per_sample,
        tokens_per_sec_total=tps_total,
        samples_per_sec=sps,
        avg_gpu_util_pct=avg_u,
        peak_gpu_util_pct=peak_u,
        avg_gpu_mem_gb=avg_m,
        peak_gpu_mem_gb=peak_m,
        nvml_samples=n_smp,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        notes=note,
    )


# ---------------------------------------------------------------------------
# CSV writing
# ---------------------------------------------------------------------------

def write_results_csv(path: str, rows: List[RunResult]):
    if not rows:
        return
    fieldnames = list(asdict(rows[0]).keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    print(f"[csv] wrote {len(rows)} rows -> {path}", flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_io_pairs(s: str) -> List[Tuple[int, int]]:
    """Parse '128,128;512,512;1024,1024' (or comma-only repeated form)."""
    pairs: List[Tuple[int, int]] = []
    for chunk in s.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split(",")]
        if len(parts) != 2:
            raise argparse.ArgumentTypeError(
                f"each --io-pairs entry must be 'in,out' (got {chunk!r})")
        pairs.append((int(parts[0]), int(parts[1])))
    if not pairs:
        raise argparse.ArgumentTypeError("--io-pairs is empty")
    return pairs


def parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark diffusion vs autoregressive LMs on GPU.")
    p.add_argument("--model", required=True, choices=sorted(MODELS.keys()),
                   help="Which model to benchmark (one per run).")
    p.add_argument("--sweep", required=True, choices=["batch", "seqlen"],
                   help="What to sweep over.")
    # sweep: batch
    p.add_argument("--batch-sizes", type=parse_int_list, default=[1, 2, 4, 8],
                   help="Comma-separated batch sizes for --sweep batch (default 1,2,4,8).")
    p.add_argument("--in-len", type=int, default=512,
                   help="Input length when sweeping batch size (default 512).")
    p.add_argument("--out-len", type=int, default=512,
                   help="Output length when sweeping batch size (default 512).")
    # sweep: seqlen
    p.add_argument("--io-pairs", type=parse_io_pairs,
                   default=parse_io_pairs("128,128;256,256;512,512;1024,1024"),
                   help='Semicolon-separated "in,out" pairs for --sweep seqlen '
                        '(default "128,128;256,256;512,512;1024,1024").')
    p.add_argument("--batch-size", type=int, default=1,
                   help="Batch size when sweeping seqlen (default 1).")
    # iteration / timing
    p.add_argument("--warmup", type=int, default=3,
                   help="Untimed warmup iterations per config (default 3).")
    p.add_argument("--iters", type=int, default=10,
                   help="Timed iterations per config (default 10).")
    # diffusion-specific
    p.add_argument("--block-size", type=int, default=None,
                   help="Block size. llada-8b default = out_len; llada2.1-mini default = 32; "
                        "ignored for llama3-8b and dream-7b.")
    p.add_argument("--steps", type=int, default=None,
                   help="Total diffusion steps for llada-8b / dream-7b. "
                        "Default = out_len. Ignored for llada2.1-mini "
                        "(threshold-based) and llama3-8b.")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="Sampling temperature (default 0.0 = greedy).")
    # io
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16",
                   help="Compute dtype (default bf16).")
    p.add_argument("--device-index", type=int, default=0,
                   help="CUDA device index for NVML sampling (default 0).")
    p.add_argument("--out-dir", default=".",
                   help="Directory to write CSV into (default '.').")
    p.add_argument("--out-csv", default=None,
                   help="Override the output CSV path.")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = build_parser().parse_args()

    if not torch.cuda.is_available():
        print("[fatal] CUDA is not available.", flush=True)
        sys.exit(1)

    dtype = {"bf16": torch.bfloat16,
             "fp16": torch.float16,
             "fp32": torch.float32}[args.dtype]
    device = f"cuda:{args.device_index}"
    torch.cuda.set_device(args.device_index)

    entry = MODELS[args.model]
    print(f"[info] benchmarking {entry.key} ({entry.hf_id})  family={entry.family}",
          flush=True)
    print(f"[info] device={device}  dtype={args.dtype}  "
          f"sweep={args.sweep}  warmup={args.warmup}  iters={args.iters}",
          flush=True)

    model, tok = load_model_and_tokenizer(entry, dtype, device)
    gen_fn = build_generate_fn(entry, model, tok, args)
    sampler = GPUSampler(device_index=args.device_index)

    # ---- build configs ----
    configs: List[Tuple[int, int, int]] = []  # (batch_size, in_len, out_len)
    if args.sweep == "batch":
        for bs in args.batch_sizes:
            configs.append((bs, args.in_len, args.out_len))
    else:  # seqlen
        for in_len, out_len in args.io_pairs:
            configs.append((args.batch_size, in_len, out_len))

    # ---- run ----
    rows: List[RunResult] = []
    for bs, in_len, out_len in configs:
        try:
            res = time_one_config(entry, gen_fn, tok, args,
                                  batch_size=bs, in_len=in_len, out_len=out_len,
                                  sampler=sampler)
            rows.append(res)
        except torch.cuda.OutOfMemoryError as e:
            print(f"[oom] bs={bs} in={in_len} out={out_len}: {e}", flush=True)
            torch.cuda.empty_cache()
        except AssertionError as e:
            print(f"[skip] bs={bs} in={in_len} out={out_len} — {e}", flush=True)
        except Exception as e:
            print(f"[error] bs={bs} in={in_len} out={out_len}: {type(e).__name__}: {e}",
                  flush=True)

    # ---- write csv ----
    if args.out_csv is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        os.makedirs(args.out_dir, exist_ok=True)
        out_csv = os.path.join(
            args.out_dir, f"results_{entry.key}_{args.sweep}_{ts}.csv")
    else:
        out_csv = args.out_csv

    write_results_csv(out_csv, rows)
    sampler.shutdown()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()