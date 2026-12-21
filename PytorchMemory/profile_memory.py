"""
Memory profiling for AR (Llama-3-8B) and diffusion LLMs
(LLaDA-8B, Dream-7B, LLaDA2.1-mini).

Two outputs per model:
    1. <tag>_seq_sweep.csv    -- peak/weights/kv/activation memory vs seq_len
    2. <tag>_step_trace.csv   -- memory_allocated after each generation step
                                  at a single fixed (in_len, out_len) config

Run only one model per invocation. Examples:

    # Cartesian product of (in_lens) x (out_lens):
    python profile_memory.py --model llama3 \
        --in-lens 256 512 1024 --out-lens 256 512 1024 \
        --trace-in 1024 --trace-out 1024

    # Or specify exact (in, out) pairs (one row per pair):
    python profile_memory.py --model llama3 \
        --pairs 32,32 64,64 128,128 256,256 512,512 1024,1024 \
        --trace-in 1024 --trace-out 1024

    python profile_memory.py --model llada \
        --pairs 32,32 32,96 32,224 32,480 \
        --trace-in 1024 --trace-out 1024
        # block_length defaults to out_len, steps defaults to out_len

    python profile_memory.py --model dream \
        --pairs 32,32 32,96 32,224 \
        --trace-in 1024 --trace-out 1024

    python profile_memory.py --model llada2 \
        --pairs 32,32 32,96 32,224 \
        --trace-in 1024 --trace-out 1024
        # block_length defaults to 32, steps defaults to out_len
"""

import argparse
import csv
import gc
import math
import os
from contextlib import contextmanager
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Compatibility shim: create_bidirectional_mask missing in transformers <=4.57
# ---------------------------------------------------------------------------

def _patch_transformers_bidirectional_mask():
    import transformers.masking_utils as _mu
    if hasattr(_mu, "create_bidirectional_mask"):
        return

    def create_bidirectional_mask(config, inputs_embeds: torch.Tensor, attention_mask):
        """Non-causal mask for masked diffusion LMs (all tokens attend to all non-padding tokens)."""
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
# Model registry
# ---------------------------------------------------------------------------

MODEL_INFO = {
    "llama3":  {"hf_id": "meta-llama/Meta-Llama-3-8B",   "kind": "ar"},
    "llada":   {"hf_id": "GSAI-ML/LLaDA-8B-Base",         "kind": "diffusion_llada"},
    "dream":   {"hf_id": "Dream-org/Dream-v0-Base-7B",    "kind": "diffusion_dream"},
    "llada2":  {"hf_id": "inclusionAI/LLaDA2.1-mini",     "kind": "diffusion_llada2"},
}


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
# Dummy prompt helpers
# ---------------------------------------------------------------------------

def make_dummy_input_ids(
    batch_size: int,
    in_len: int,
    vocab_size: int,
    device: torch.device,
    bos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """
    Build a (batch_size, in_len) tensor of random token ids in [0, vocab_size).
    First token set to bos when provided, but only if in_len >= 1.
    """
    # Avoid the very last few ids (some models reserve them, e.g. mask token).
    # Use a generous safety margin.
    safe_vocab = max(100, vocab_size - 1024)
    ids = torch.randint(
        low=0,
        high=safe_vocab,
        size=(batch_size, in_len),
        dtype=torch.long,
        device=device,
    )
    if bos_token_id is not None and in_len > 0:
        ids[:, 0] = bos_token_id
    return ids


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


def write_trace_csv(path: str, model_tag: str, trace: List[float], total_steps: int):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "step", "memory_allocated_gb", "total_steps"])
        w.writeheader()
        for i, m in enumerate(trace):
            w.writerow({
                "model": model_tag,
                "step": i,
                "memory_allocated_gb": m,
                "total_steps": total_steps,
            })


# ---------------------------------------------------------------------------
# Per-step recorder
# ---------------------------------------------------------------------------

class StepRecorder:
    """Append cur_alloc (in GB) every time record() is called."""
    def __init__(self):
        self.values: List[float] = []

    def record(self):
        self.values.append(gb(cur_alloc_bytes()))

    def reset(self):
        self.values = []


# ===========================================================================
#  LLaMA-3 (autoregressive)
# ===========================================================================

class LlamaRunner:
    def __init__(self, hf_id: str, dtype: torch.dtype, device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, torch_dtype=dtype
        ).to(device).eval()
        self.device = device
        self.dtype = dtype
        self.vocab_size = self.model.config.vocab_size
        self.bos = self.tokenizer.bos_token_id

    def kv_bytes_per_token(self) -> int:
        """
        Analytic KV cache size per token for HF Llama:
            2 (k, v) * num_hidden_layers * num_key_value_heads
                    * head_dim * dtype_bytes
        head_dim = hidden_size / num_attention_heads.
        Works for both MHA (kv_heads == num_heads) and GQA.
        """
        cfg = self.model.config
        num_layers = cfg.num_hidden_layers
        num_kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        # bf16 / fp16 = 2 bytes, fp32 = 4 bytes
        dtype_bytes = torch.tensor([], dtype=self.dtype).element_size()
        return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes

    def build_inputs(self, batch_size: int, in_len: int):
        input_ids = make_dummy_input_ids(
            batch_size, in_len, self.vocab_size, self.device, bos_token_id=self.bos,
        )
        attention_mask = torch.ones_like(input_ids)
        return input_ids, attention_mask

    @torch.no_grad()
    def warmup(self, batch_size: int):
        ids, am = self.build_inputs(batch_size, in_len=16)
        _ = self.model.generate(
            input_ids=ids, attention_mask=am,
            max_new_tokens=8, min_new_tokens=8, do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id, use_cache=True,
        )
        cuda_sync_and_collect()

    @torch.no_grad()
    def run_inference_capture_kv(
        self, batch_size: int, in_len: int, out_len: int
    ) -> Tuple[int, int]:
        """
        Returns (peak_bytes, end_of_gen_alloc_bytes).
        end_of_gen_alloc captures weights + KV cache (allocated, not freed yet).
        """
        ids, am = self.build_inputs(batch_size, in_len)

        # Force min_new_tokens == max_new_tokens to actually generate out_len tokens.
        # Setting eos_token_id to None and using min_new_tokens guarantees length.
        cuda_sync_and_collect()
        reset_peak()

        # Run generate
        out = self.model.generate(
            input_ids=ids,
            attention_mask=am,
            max_new_tokens=out_len,
            min_new_tokens=out_len,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=None,  # don't stop early
            use_cache=True,
            return_dict_in_generate=True,
        )

        torch.cuda.synchronize()
        peak = peak_alloc_bytes()

        # Capture KV cache while it's still alive: past_key_values is on
        # the returned object when use_cache=True.
        kv_alloc_now = cur_alloc_bytes()

        # Drop refs and return
        del out, ids, am
        cuda_sync_and_collect()
        return peak, kv_alloc_now

    @torch.no_grad()
    def run_inference_with_step_trace(
        self, batch_size: int, in_len: int, out_len: int, recorder: StepRecorder,
    ) -> int:
        """Run generate while recording memory after each AR decode step."""
        from transformers import LogitsProcessor

        class MemRecorder(LogitsProcessor):
            def __init__(self, rec): self.rec = rec
            def __call__(self, input_ids, scores):
                # Called once per generated token (after the forward pass that
                # produced these scores). Sync to make the measurement accurate.
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.rec.record()
                return scores

        ids, am = self.build_inputs(batch_size, in_len)
        cuda_sync_and_collect()
        reset_peak()
        recorder.reset()

        _ = self.model.generate(
            input_ids=ids,
            attention_mask=am,
            max_new_tokens=out_len,
            min_new_tokens=out_len,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=None,
            use_cache=True,
            logits_processor=[MemRecorder(recorder)],
        )

        total_steps = len(recorder.values)
        del ids, am
        cuda_sync_and_collect()
        return total_steps


# ===========================================================================
#  LLaDA-8B (diffusion, custom generate vendored from
#  https://github.com/ML-GSAI/LLaDA/blob/main/generate.py)
# ===========================================================================

# The mask id LLaDA-8B uses (per their guidelines).
LLADA_MASK_ID = 126336


def _add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0.0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel


def _get_num_transfer_tokens(mask_index: torch.Tensor, steps: int) -> torch.Tensor:
    # Per LLaDA: distribute the masked tokens across `steps` evenly.
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    out = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.long) + base
    for i in range(mask_num.size(0)):
        out[i, : remainder[i]] += 1
    return out


@torch.no_grad()
def llada_generate(
    model,
    prompt: torch.Tensor,
    steps: int = 128,
    gen_length: int = 128,
    block_length: int = 128,
    temperature: float = 0.0,
    cfg_scale: float = 0.0,
    remasking: str = "low_confidence",
    mask_id: int = LLADA_MASK_ID,
    on_step: Optional[Callable[[int], None]] = None,
):
    """
    Faithful re-implementation of LLaDA-8B's generate(), with an optional
    per-step callback `on_step(step_idx)` so we can record memory.

    `steps` is the *total* number of denoising steps across all blocks
    (matches the original LLaDA convention).
    """
    bs = prompt.shape[0]
    x = torch.full(
        (bs, prompt.shape[1] + gen_length), mask_id, dtype=torch.long, device=model.device
    )
    x[:, : prompt.shape[1]] = prompt.clone()

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0, "gen_length must be divisible by block_length"
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0, "steps must be divisible by num_blocks"
    steps_per_block = steps // num_blocks

    global_step = 0
    for num_block in range(num_blocks):
        block_start = prompt.shape[1] + num_block * block_length
        block_end = prompt.shape[1] + (num_block + 1) * block_length
        block_mask_index = (x[:, block_start:block_end] == mask_id)
        num_transfer_tokens = _get_num_transfer_tokens(block_mask_index, steps_per_block)

        for i in range(steps_per_block):
            mask_index = (x == mask_id)
            if cfg_scale > 0.0:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_in = torch.cat([x, un_x], dim=0)
                logits = model(x_in).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1.0) * (logits - un_logits)
            else:
                logits = model(x).logits

            logits_with_noise = _add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if remasking == "low_confidence":
                p = F.softmax(logits.to(torch.float64), dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=x0.unsqueeze(-1)), -1)
            elif remasking == "random":
                x0_p = torch.rand(x0.shape, device=x0.device, dtype=torch.float64)
            else:
                raise NotImplementedError(remasking)

            # Don't change tokens beyond the current block.
            x0_p[:, block_end:] = -math.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, torch.full_like(x0_p, -math.inf))

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x.device)
            for j in range(confidence.shape[0]):
                k = num_transfer_tokens[j, i].item()
                if k > 0:
                    _, top_idx = torch.topk(confidence[j], k=k)
                    transfer_index[j, top_idx] = True
            x[transfer_index] = x0[transfer_index]

            del logits
            if remasking == "low_confidence":
                del p

            if on_step is not None:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                on_step(global_step)
            global_step += 1

    return x


class LladaRunner:
    def __init__(self, hf_id: str, dtype: torch.dtype, device: torch.device):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            hf_id, trust_remote_code=True, torch_dtype=dtype,
        ).to(device).eval()
        self.device = device
        self.vocab_size = self.model.config.vocab_size

    def build_inputs(self, batch_size: int, in_len: int):
        # Avoid the LLaDA mask id and reserved area at the top of the vocab.
        return make_dummy_input_ids(
            batch_size, in_len, self.vocab_size, self.device, bos_token_id=None,
        )

    @torch.no_grad()
    def warmup(self, batch_size: int):
        prompt = self.build_inputs(batch_size, in_len=16)
        _ = llada_generate(
            self.model, prompt,
            steps=8, gen_length=8, block_length=8,
            temperature=0.0, cfg_scale=0.0, remasking="low_confidence",
        )
        cuda_sync_and_collect()

    @torch.no_grad()
    def run_inference(
        self, batch_size: int, in_len: int, out_len: int,
        block_length: int, steps: int,
        recorder: Optional[StepRecorder] = None,
    ) -> Tuple[int, int]:
        prompt = self.build_inputs(batch_size, in_len)
        cuda_sync_and_collect()
        reset_peak()
        if recorder is not None:
            recorder.reset()

        on_step = (lambda _i: recorder.record()) if recorder is not None else None
        out = llada_generate(
            self.model, prompt,
            steps=steps, gen_length=out_len, block_length=block_length,
            temperature=0.0, cfg_scale=0.0, remasking="low_confidence",
            on_step=on_step,
        )
        torch.cuda.synchronize()
        peak = peak_alloc_bytes()
        # Free the input prompt and the returned `x` tensor BEFORE sampling
        # end_alloc. Otherwise these int64 bookkeeping tensors (8 bytes/token
        # each) get attributed to the "kv_cache" column even though
        # full-attention diffusion has no real KV cache.
        del out, prompt
        torch.cuda.synchronize()
        end_alloc = cur_alloc_bytes()
        cuda_sync_and_collect()
        return peak, end_alloc


# ===========================================================================
#  Dream-7B (uses model.diffusion_generate with a per-step hook)
# ===========================================================================

class DreamRunner:
    def __init__(self, hf_id: str, dtype: torch.dtype, device: torch.device):
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            hf_id, trust_remote_code=True, torch_dtype=dtype,
        ).to(device).eval()
        self.device = device
        self.vocab_size = self.model.config.vocab_size

    def build_inputs(self, batch_size: int, in_len: int):
        ids = make_dummy_input_ids(batch_size, in_len, self.vocab_size, self.device)
        am = torch.ones_like(ids)
        return ids, am

    @torch.no_grad()
    def warmup(self, batch_size: int):
        ids, am = self.build_inputs(batch_size, in_len=16)
        _ = self.model.diffusion_generate(
            ids, attention_mask=am,
            max_new_tokens=8, steps=4,
            temperature=0.0, top_p=None, alg="entropy", alg_temp=0.0,
            output_history=False, return_dict_in_generate=True,
        )
        cuda_sync_and_collect()

    @torch.no_grad()
    def run_inference(
        self, batch_size: int, in_len: int, out_len: int, steps: int,
        recorder: Optional[StepRecorder] = None,
    ) -> Tuple[int, int]:
        ids, am = self.build_inputs(batch_size, in_len)
        cuda_sync_and_collect()
        reset_peak()
        if recorder is not None:
            recorder.reset()

        def hook(step, x, logits):
            if recorder is not None:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                recorder.record()
            return x

        kwargs = dict(
            attention_mask=am,
            max_new_tokens=out_len,
            steps=steps,
            temperature=0.0,
            top_p=None,
            alg="entropy",
            alg_temp=0.0,
            output_history=False,
            return_dict_in_generate=True,
            generation_tokens_hook_func=hook,
        )

        out = self.model.diffusion_generate(ids, **kwargs)

        torch.cuda.synchronize()
        peak = peak_alloc_bytes()
        # Free the input ids/am and the generate() return value BEFORE
        # sampling end_alloc. Otherwise these int64 bookkeeping tensors
        # (8 bytes/token each) get attributed to the "kv_cache" column even
        # though full-attention diffusion has no real KV cache.
        del out, ids, am
        torch.cuda.synchronize()
        end_alloc = cur_alloc_bytes()
        cuda_sync_and_collect()
        return peak, end_alloc


# ===========================================================================
#  LLaDA2.1-mini (custom .generate from trust_remote_code)
# ===========================================================================

class Llada2Runner:
    """
    LLaDA2.1-mini ships a custom `model.generate(...)` via trust_remote_code.
    Its denoising loop calls the model's forward once per step, so we
    monkey-patch forward to record memory after every call.
    """
    def __init__(self, hf_id: str, dtype: torch.dtype, device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            hf_id, trust_remote_code=True, torch_dtype=dtype,
        ).to(device).eval()
        self.device = device
        self.vocab_size = self.model.config.vocab_size

    def build_inputs(self, batch_size: int, in_len: int):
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
    def _forward_hook(self, recorder: StepRecorder):
        """Wrap the model's forward so each call records memory."""
        original = self.model.forward

        def wrapped(*args, **kwargs):
            out = original(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            recorder.record()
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
        recorder: Optional[StepRecorder] = None,
    ) -> Tuple[int, int]:
        """Returns (peak_bytes, end_alloc_bytes).

        end_alloc is sampled after deleting the input ids and generate output
        so it captures only weights + persistent workspace (no KV, since
        LLaDA2.1-mini does not cache KV between denoising steps).

        If `recorder` is provided (for the per-step trace CSV), a forward hook
        records cur_alloc after every model.forward() call.
        """
        ids = self.build_inputs(batch_size, in_len)
        cuda_sync_and_collect()
        reset_peak()
        if recorder is not None:
            recorder.reset()

        gen_kwargs = dict(
            inputs=ids,
            eos_early_stop=False,
            gen_length=out_len,
            block_length=block_length,
            steps=steps,
            temperature=0.0,
        )

        if recorder is not None:
            with self._forward_hook(recorder):
                out = self.model.generate(**gen_kwargs)
        else:
            out = self.model.generate(**gen_kwargs)

        torch.cuda.synchronize()
        peak = peak_alloc_bytes()
        # Free generate output and input ids before sampling end_alloc so that
        # bookkeeping tensors don't inflate the kv_cache column.
        del out, ids
        torch.cuda.synchronize()
        end_alloc = cur_alloc_bytes()
        cuda_sync_and_collect()
        return peak, end_alloc


# ===========================================================================
#  Driver
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODEL_INFO.keys()))
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="cuda")

    # Sweep dimensions. Two mutually-exclusive modes:
    #   * --pairs "32,32" "64,64" "128,128"  -> exactly those (in, out) pairs
    #   * --in-lens / --out-lens              -> cartesian product of the two
    p.add_argument(
        "--pairs", type=str, nargs="+", default=None,
        help="List of explicit 'in_len,out_len' pairs, e.g. "
             "--pairs 32,32 64,64 128,128. Overrides --in-lens/--out-lens.",
    )
    p.add_argument("--in-lens", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--out-lens", type=int, nargs="+", default=[256, 512, 1024])

    # Trace config: a single fixed (in_len, out_len) for the per-step trace.
    p.add_argument("--trace-in", type=int, default=1024)
    p.add_argument("--trace-out", type=int, default=1024)

    # Diffusion-specific knobs (default per the spec, depend on model).
    p.add_argument("--block-length", type=int, default=None,
                   help="Block size for LLaDA / LLaDA2.1. "
                        "Defaults: llada2 -> 32, llada -> out_len.")
    p.add_argument("--steps", type=int, default=None,
                   help="Total denoising steps for diffusion models. "
                        "Default: out_len (so steps == AR generated tokens).")

    p.add_argument("--out-dir", default="profile_out")
    p.add_argument("--trace-only", action="store_true",
                   help="Skip the sequence-length sweep and only run the per-step trace.")
    return p.parse_args()


def resolve_dtype(s: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[s]


def resolve_block_length(args, out_len: int) -> int:
    if args.block_length is not None:
        return args.block_length
    if args.model == "llada2":
        return 32
    if args.model == "llada":
        return out_len
    return 0  # not applicable


def resolve_steps(args, out_len: int) -> int:
    if args.steps is not None:
        return args.steps
    return out_len


def build_sweep_pairs(args) -> List[Tuple[int, int]]:
    """
    Returns the list of (in_len, out_len) pairs to sweep.

    If --pairs is given, parse it as comma-separated 'in,out' strings.
    Otherwise sweep the cartesian product of --in-lens and --out-lens.
    """
    if args.pairs:
        pairs: List[Tuple[int, int]] = []
        for s in args.pairs:
            parts = s.split(",")
            if len(parts) != 2:
                raise ValueError(
                    f"--pairs entries must be 'in,out'; got {s!r}"
                )
            pairs.append((int(parts[0]), int(parts[1])))
        return pairs
    return [(i, o) for i in args.in_lens for o in args.out_lens]


# ---- Per-run wrappers that return (peak_gb, weights_gb, kv_gb, act_gb) ----

def measure_ar(runner: LlamaRunner, weights_bytes: int,
               batch_size: int, in_len: int, out_len: int,
               baseline_residual_bytes: int = 0) -> dict:
    """
    Measure peak / weights / KV / activations for an AR (Llama) model.

    KV is measured empirically: end_alloc - weights - baseline_residual.
    end_alloc is sampled while past_key_values is still alive on the
    returned generate() output. baseline_residual (cuBLAS workspace etc.)
    is snapshotted post-warmup and subtracted so it doesn't over-count.

    Activations: peak - weights - kv.
    """
    peak, end_alloc = runner.run_inference_capture_kv(batch_size, in_len, out_len)

    # Empirical KV: live allocation minus weights minus the persistent
    # workspace baseline that has nothing to do with KV.
    kv_bytes = max(0, end_alloc - weights_bytes - baseline_residual_bytes)

    # Activations = transient peak above the persistent (weights + KV) budget.
    act_bytes = max(0, peak - weights_bytes - kv_bytes)

    return {
        "weights_gb": gb(weights_bytes),
        "kv_cache_gb": gb(kv_bytes),
        "activations_gb": gb(act_bytes),
        "peak_total_gb": gb(peak),
    }


def measure_diffusion(peak_bytes: int, end_alloc_bytes: int,
                      weights_bytes: int,
                      baseline_residual_bytes: int = 0) -> dict:
    """
    Memory decomposition for diffusion LLMs (Dream, LLaDA-8B, LLaDA2.1-mini).

    None of these models cache KV between denoising steps — every step
    re-runs full attention from scratch. So the true KV at the end of
    generate() is 0, and any residual allocation above weights is persistent
    workspace (cuBLAS, allocator fragmentation, retained tensors).

    `baseline_residual_bytes` is the post-warmup "above-weights" allocation,
    snapshotted before the sweep starts. Subtracting it gives a kv estimate
    that should be ~0 for these models, which is the true measured value.
    Activations = peak - weights - kv captures all transient memory above the
    persistent baseline (flash-attention intermediates, logits buffer, etc.).
    """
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
    info = MODEL_INFO[args.model]
    dtype = resolve_dtype(args.dtype)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[info] model={args.model} hf_id={info['hf_id']} dtype={args.dtype} "
          f"device={args.device} batch_size={args.batch_size}", flush=True)

    # -------------------- Load model & snapshot weights --------------------
    cuda_sync_and_collect()
    pre_load_alloc = cur_alloc_bytes()

    if info["kind"] == "ar":
        runner = LlamaRunner(info["hf_id"], dtype, device)
    elif info["kind"] == "diffusion_llada":
        runner = LladaRunner(info["hf_id"], dtype, device)
    elif info["kind"] == "diffusion_dream":
        runner = DreamRunner(info["hf_id"], dtype, device)
    elif info["kind"] == "diffusion_llada2":
        runner = Llada2Runner(info["hf_id"], dtype, device)
    else:
        raise ValueError(info["kind"])

    cuda_sync_and_collect()
    post_load_alloc = cur_alloc_bytes()
    weights_bytes = post_load_alloc - pre_load_alloc
    print(f"[info] weights allocated: {gb(weights_bytes):.3f} GB "
          f"(snapshot of cur_alloc post-load minus pre-load)", flush=True)

    # -------------------- Warmup ONCE --------------------
    print("[info] warming up...")
    runner.warmup(args.batch_size)
    cuda_sync_and_collect()
    # Snapshot the persistent allocator footprint above weights right after
    # warmup. This captures cuBLAS/cuDNN workspaces, allocator fragmentation,
    # and any small bookkeeping tensors the model holds onto between calls.
    # We subtract this from end-of-generate allocations later so they don't
    # contaminate the KV measurement.
    post_warmup_alloc = cur_alloc_bytes()
    baseline_residual_bytes = max(0, post_warmup_alloc - weights_bytes)
    print(f"[info] warmup done. baseline_residual={gb(baseline_residual_bytes):.4f} GB "
          f"(persistent above-weights footprint after warmup)", flush=True)

    # ============================================================
    #  Sweep: peak / weights / kv / activations across seq lengths
    # ============================================================
    if args.trace_only:
        print("[info] --trace-only set, skipping sequence-length sweep", flush=True)
    else:
        sweep_rows: List[dict] = []
        sweep_pairs = build_sweep_pairs(args)
        print(f"[info] starting sequence-length sweep over {len(sweep_pairs)} (in, out) pairs",
              flush=True)
        for in_len, out_len in sweep_pairs:
            cuda_sync_and_collect()
            reset_peak()

            try:
                if info["kind"] == "ar":
                    metrics = measure_ar(runner, weights_bytes,
                                         args.batch_size, in_len, out_len,
                                         baseline_residual_bytes=baseline_residual_bytes)
                elif info["kind"] == "diffusion_llada":
                    bl = resolve_block_length(args, out_len)
                    st = resolve_steps(args, out_len)
                    peak, end_alloc = runner.run_inference(
                        args.batch_size, in_len, out_len,
                        block_length=bl, steps=st, recorder=None,
                    )
                    metrics = measure_diffusion(
                        peak, end_alloc, weights_bytes,
                        baseline_residual_bytes=baseline_residual_bytes,
                    )
                elif info["kind"] == "diffusion_dream":
                    st = resolve_steps(args, out_len)
                    peak, end_alloc = runner.run_inference(
                        args.batch_size, in_len, out_len,
                        steps=st, recorder=None,
                    )
                    metrics = measure_diffusion(
                        peak, end_alloc, weights_bytes,
                        baseline_residual_bytes=baseline_residual_bytes,
                    )
                elif info["kind"] == "diffusion_llada2":
                    bl = resolve_block_length(args, out_len)
                    st = resolve_steps(args, out_len)
                    peak, end_alloc = runner.run_inference(
                        args.batch_size, in_len, out_len,
                        block_length=bl, steps=st,
                    )
                    metrics = measure_diffusion(
                        peak, end_alloc, weights_bytes,
                        baseline_residual_bytes=baseline_residual_bytes,
                    )

            except torch.cuda.OutOfMemoryError as e:
                print(f"[oom] in_len={in_len} out_len={out_len}: {e}", flush=True)
                cuda_sync_and_collect()
                metrics = {"weights_gb": gb(weights_bytes),
                           "kv_cache_gb": float("nan"),
                           "activations_gb": float("nan"),
                           "peak_total_gb": float("nan")}

            row = {
                "model": args.model,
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

        sweep_path = os.path.join(args.out_dir, f"{args.model}_seq_sweep.csv")
        write_sweep_csv(sweep_path, sweep_rows)
        print(f"[info] wrote {sweep_path}", flush=True)

    # ============================================================
    #  Per-step trace at a single (trace-in, trace-out)
    # ============================================================
    print(f"[info] running per-step trace at in={args.trace_in} out={args.trace_out}", flush=True)
    recorder = StepRecorder()
    cuda_sync_and_collect()
    reset_peak()

    if info["kind"] == "ar":
        total_steps = runner.run_inference_with_step_trace(
            args.batch_size, args.trace_in, args.trace_out, recorder,
        )
    elif info["kind"] == "diffusion_llada":
        bl = resolve_block_length(args, args.trace_out)
        st = resolve_steps(args, args.trace_out)
        runner.run_inference(
            args.batch_size, args.trace_in, args.trace_out,
            block_length=bl, steps=st, recorder=recorder,
        )
        total_steps = st
    elif info["kind"] == "diffusion_dream":
        st = resolve_steps(args, args.trace_out)
        runner.run_inference(
            args.batch_size, args.trace_in, args.trace_out,
            steps=st, recorder=recorder,
        )
        total_steps = st
    elif info["kind"] == "diffusion_llada2":
        bl = resolve_block_length(args, args.trace_out)
        st = resolve_steps(args, args.trace_out)
        runner.run_inference(
            args.batch_size, args.trace_in, args.trace_out,
            block_length=bl, steps=st, recorder=recorder,
        )
        total_steps = st

    trace_path = os.path.join(args.out_dir, f"{args.model}_step_trace.csv")
    write_trace_csv(trace_path, args.model, recorder.values, total_steps)
    print(f"[info] wrote {trace_path} ({len(recorder.values)} step records, "
          f"reported total_steps={total_steps})", flush=True)

    print("[info] done.", flush=True)


if __name__ == "__main__":
    main()