#!/usr/bin/env python3
"""
PyTorch Profiler Script for LLaDA 2.0/2.1 Models (100B MoE)

Supports three loading modes:
  1. Single GPU                  (default)
  2. Single-node multi-GPU       --use_device_map --num_gpus N
  3. Multi-node tensor parallel  --tensor_parallel
     Launch with torchrun (see mysbatchscript_profile_multinode for sbatch example)
"""

import os
import time
import json
import argparse
from pathlib import Path
from typing import List, Tuple

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.profiler import profile, ProfilerActivity, schedule


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def setup_distributed() -> tuple[int, int, int]:
    """
    Initialise NCCL process group from environment variables set by torchrun.
    Returns (rank, local_rank, world_size).
    """
    rank       = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


# ---------------------------------------------------------------------------
# Profiler class
# ---------------------------------------------------------------------------

class LLaDA2Profiler:
    """Profiler for LLaDA 2.0/2.1 diffusion models."""

    def __init__(
        self,
        model_name: str,
        output_dir: str = "./profile_traces_llada2",
        num_gpus: int = 1,
        use_device_map: bool = False,
        tensor_parallel: bool = False,
        dtype: str = "bfloat16",
        warmup_runs: int = 3,
        use_flash_attention_2: bool = False,
        temperature: float = 0.0,
        eos_early_stop: bool = True,
        # distributed state (injected by main() when using torchrun)
        rank: int = 0,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        self.model_name        = model_name
        self.num_gpus          = num_gpus
        self.use_device_map    = use_device_map
        self.tensor_parallel   = tensor_parallel
        self.warmup_runs       = warmup_runs
        self.use_flash_attention_2 = use_flash_attention_2
        self.temperature       = temperature
        self.eos_early_stop    = eos_early_stop
        self.rank              = rank
        self.local_rank        = local_rank
        self.world_size        = world_size
        self.is_main           = (rank == 0)

        self.dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.dtype     = self.dtype_map.get(dtype, torch.bfloat16)
        self.dtype_str = dtype

        self.model_short_name = model_name.split("/")[-1].replace("-", "_").lower()

        # Only rank 0 creates output directories
        if self.is_main:
            self.output_dir   = Path(output_dir)
            self.traces_dir   = self.output_dir / "traces"
            self.metadata_dir = self.output_dir / "metadata"
            for d in (self.output_dir, self.traces_dir, self.metadata_dir):
                d.mkdir(parents=True, exist_ok=True)
        else:
            self.output_dir   = Path(output_dir)
            self.traces_dir   = self.output_dir / "traces"
            self.metadata_dir = self.output_dir / "metadata"

        self._log(f"Loading LLaDA 2.0/2.1 model: {self.model_name}")
        self._configure_sdpa()
        self._load_tokenizer()
        self._load_model()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str):
        """Print only from rank 0."""
        if self.is_main:
            print(msg, flush=True)

    def _configure_sdpa(self):
        if self.use_flash_attention_2:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(False)
            self._log("  → Enabled Flash Attention backend")
        else:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            self._log("  → Using eager (math) backend")

    def _load_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )

    def _load_model(self):
        self._log(f"dtype={self.dtype_str}  device_map={self.use_device_map}  "
                  f"tensor_parallel={self.tensor_parallel}  "
                  f"world_size={self.world_size}")

        if self.tensor_parallel:
            # ----------------------------------------------------------------
            # Tensor-parallel path: transformers tp_plan="auto"
            # Requires torchrun; each rank owns local_rank GPU.
            # The DeviceMesh defaults to the initialised process group so we
            # don't need to build one explicitly.
            # ----------------------------------------------------------------
            self._log(f"Loading model with tp_plan='auto' across {self.world_size} rank(s)...")
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    tp_plan="auto",
                    torch_dtype=self.dtype,
                    trust_remote_code=True,
                )
            except Exception as e:
                raise RuntimeError(
                    f"tp_plan='auto' failed: {e}\n"
                    "The custom model code may not define _tp_plan. "
                    "Install DeepSpeed and use --use_device_map with a single node, "
                    "or ask the model authors to add a tp_plan."
                ) from e

            # With tp_plan, the model is sharded onto cuda:{local_rank}
            self._input_device = torch.device(f"cuda:{self.local_rank}")

        elif self.use_device_map:
            # ----------------------------------------------------------------
            # Single-node pipeline path: device_map="auto"
            # ----------------------------------------------------------------
            self._log(f"Loading model with device_map='auto' across {self.num_gpus} GPU(s)...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                device_map="auto",
                max_memory={i: "75GiB" for i in range(self.num_gpus)},
                trust_remote_code=True,
            )
            hf_device_map   = getattr(self.model, "hf_device_map", {})
            embed_dev       = hf_device_map.get("model.embed_tokens", "cuda:0")
            self._input_device = torch.device(embed_dev)

        else:
            # ----------------------------------------------------------------
            # Single-GPU path
            # ----------------------------------------------------------------
            self._log("Loading model on single GPU (cuda:0)...")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                trust_remote_code=True,
            )
            self.model = self.model.to("cuda:0")
            self._input_device = torch.device("cuda:0")

        self.model.eval()
        self.max_seq_len = self.model.config.max_position_embeddings
        self._log(f"Max sequence length: {self.max_seq_len}")
        self._log("Model loaded successfully!\n")

    # ------------------------------------------------------------------
    # Core profiling logic
    # ------------------------------------------------------------------

    def _make_input(self, input_length: int, batch_size: int) -> torch.Tensor:
        probe_ids = self.tokenizer.encode("the", add_special_tokens=False)
        filler_id = probe_ids[0]
        return torch.full(
            (batch_size, input_length), filler_id,
            dtype=torch.long, device=self._input_device
        )

    def _generate(self, input_ids, gen_length, block_length, steps):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        backend = SDPBackend.FLASH_ATTENTION if self.use_flash_attention_2 else SDPBackend.MATH
        with sdpa_kernel(backend), torch.no_grad():
            return self.model.generate(
                inputs=input_ids,
                gen_length=gen_length,
                block_length=block_length,
                steps=steps,
                temperature=self.temperature,
                eos_early_stop=self.eos_early_stop,
            )

    def _sync(self):
        """Sync local GPU then barrier across all ranks."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        barrier()

    def _warmup(self, input_length, gen_length, batch_size, steps, block_length):
        self._log(f"  Running {self.warmup_runs} warmup iterations...")
        for _ in range(self.warmup_runs):
            ids = self._make_input(input_length, batch_size)
            self._generate(ids, gen_length, block_length, steps)
            self._sync()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._log("  Warmup completed!")

    def _get_trace_name(self, batch_size, input_length, gen_length, steps, block_length):
        return (
            f"{self.model_short_name}_"
            f"bs{batch_size}_in{input_length}_gen{gen_length}_"
            f"steps{steps}_blk{block_length}_{self.dtype_str}"
        )

    def profile_inference(
        self,
        batch_size: int,
        input_length: int,
        gen_length: int,
        steps: int,
        block_length: int,
        skip_existing: bool = True,
    ) -> bool:
        trace_name = self._get_trace_name(batch_size, input_length, gen_length, steps, block_length)
        trace_path = str(self.traces_dir / trace_name)

        # Skip-check only on rank 0; broadcast decision to all ranks
        if self.is_main and skip_existing and (self.traces_dir / f"{trace_name}.json").exists():
            skip_flag = torch.tensor(1, dtype=torch.int32, device=self._input_device)
        else:
            skip_flag = torch.tensor(0, dtype=torch.int32, device=self._input_device)

        if self.world_size > 1:
            dist.broadcast(skip_flag, src=0)

        if skip_flag.item() == 1:
            self._log(f"Skipping (trace exists): {trace_name}")
            return False

        self._log(f"\n{'='*80}")
        self._log(f"Profiling: bs={batch_size} in={input_length} gen={gen_length} "
                  f"steps={steps} blk={block_length}")
        self._log(f"{'='*80}")

        self._warmup(input_length, gen_length, batch_size, steps, block_length)
        input_ids = self._make_input(input_length, batch_size)

        self._log("  Starting profiling...")

        prof_schedule = schedule(skip_first=2, wait=0, warmup=1, active=1, repeat=1)
        wall_time = 0.0

        # ----------------------------------------------------------------
        # Only rank 0 runs the torch profiler; all ranks run the generation.
        # ----------------------------------------------------------------
        if self.is_main:
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                schedule=prof_schedule,
                on_trace_ready=lambda p: p.export_chrome_trace(f"{trace_path}.json"),
                record_shapes=True,
                profile_memory=True,
                with_stack=True,
                with_flops=True,
            ) as prof:
                for step_i in range(4):
                    with torch.profiler.record_function(f"LLADA2_GENERATE::{trace_name}"):
                        t0 = time.time() if step_i == 3 else None
                        self._generate(input_ids, gen_length, block_length, steps)
                        self._sync()        # wait for all ranks
                        if t0 is not None:
                            wall_time = time.time() - t0
                    prof.step()
        else:
            # Non-main ranks just run generation to participate in TP collective ops
            for _ in range(4):
                self._generate(input_ids, gen_length, block_length, steps)
                self._sync()

        # Rank 0 writes metadata
        if self.is_main:
            total_tokens = input_length + gen_length
            throughput   = total_tokens / wall_time if wall_time > 0 else 0

            metadata = {
                "model_name":              self.model_name,
                "batch_size":              batch_size,
                "input_length":            input_length,
                "gen_length":              gen_length,
                "steps":                   steps,
                "block_length":            block_length,
                "num_gpus":                self.world_size if self.tensor_parallel else self.num_gpus,
                "tensor_parallel":         self.tensor_parallel,
                "use_device_map":          self.use_device_map,
                "dtype":                   self.dtype_str,
                "temperature":             self.temperature,
                "eos_early_stop":          self.eos_early_stop,
                "use_flash_attention_2":   self.use_flash_attention_2,
                "trace_file":              f"{trace_name}.json",
                "wall_time_seconds":       wall_time,
                "throughput_tokens_per_sec": throughput,
                "total_tokens":            total_tokens,
            }
            meta_path = self.metadata_dir / f"{trace_name}_metadata.json"
            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=2)

            print(f"  Wall time:  {wall_time:.4f}s", flush=True)
            print(f"  Throughput: {throughput:.2f} tokens/sec", flush=True)
            print(f"  Trace:      {trace_path}.json", flush=True)
            print(f"  Metadata:   {meta_path}", flush=True)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return True

    def profile_batch(self, configs: List[Tuple[int, int, int, int, int]], skip_existing: bool = True):
        total = len(configs)
        completed = skipped = 0

        self._log(f"\n{'='*80}\nStarting Batch Profiling — {total} configs\n{'='*80}\n")

        for i, (bs, in_len, gen_len, steps, blk_len) in enumerate(configs, 1):
            self._log(f"[{i}/{total}]")
            done = self.profile_inference(bs, in_len, gen_len, steps, blk_len, skip_existing)
            if done:
                completed += 1
            else:
                skipped += 1

        self._log(f"\n{'='*80}\nDone — completed={completed} skipped={skipped}\n{'='*80}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Profile LLaDA 2.0/2.1 diffusion models")

    p.add_argument("--model_name", default="inclusionAI/LLaDA2.0-flash")
    p.add_argument("--batch_sizes",   type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--input_lengths", type=int, nargs="+", default=[128, 512, 1024])
    p.add_argument("--gen_lengths",   type=int, nargs="+", default=[128, 256, 512])
    p.add_argument("--steps",         type=int, nargs="+", default=[32, 128, 256])
    p.add_argument("--block_lengths", type=int, nargs="+", default=[32])
    p.add_argument("--output_dir",    default="./profile_traces_llada2")
    p.add_argument("--num_gpus",      type=int, default=1,
                   help="GPUs for device_map path (ignored with --tensor_parallel)")
    p.add_argument("--use_device_map", action="store_true",
                   help="Single-node multi-GPU via device_map='auto'")
    p.add_argument("--tensor_parallel", action="store_true",
                   help="Multi-node/multi-GPU tensor parallelism via torchrun")
    p.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    p.add_argument("--warmup_runs",   type=int, default=3)
    p.add_argument("--no_skip_existing", action="store_true")
    p.add_argument("--use_flash_attention_2", action="store_true")
    p.add_argument("--temperature",   type=float, default=0.0)
    p.add_argument("--no_eos_early_stop", action="store_true")

    return p.parse_args()


def main():
    args = parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Initialise distributed if launched via torchrun
    rank, local_rank, world_size = setup_distributed()

    profiler = LLaDA2Profiler(
        model_name          = args.model_name,
        output_dir          = args.output_dir,
        num_gpus            = args.num_gpus,
        use_device_map      = args.use_device_map,
        tensor_parallel     = args.tensor_parallel,
        dtype               = args.dtype,
        warmup_runs         = args.warmup_runs,
        use_flash_attention_2 = args.use_flash_attention_2,
        temperature         = args.temperature,
        eos_early_stop      = not args.no_eos_early_stop,
        rank                = rank,
        local_rank          = local_rank,
        world_size          = world_size,
    )

    configs = []
    for bs in args.batch_sizes:
        for in_len in args.input_lengths:
            for gen_len in args.gen_lengths:
                if in_len + gen_len > profiler.max_seq_len:
                    if profiler.is_main:
                        print(f"Skipping (exceeds max_seq_len={profiler.max_seq_len}): "
                              f"in={in_len} gen={gen_len}")
                    continue
                for step in args.steps:
                    if step > gen_len:
                        if profiler.is_main:
                            print(f"Skipping (steps {step} > gen_len {gen_len})")
                        continue
                    for blk in args.block_lengths:
                        configs.append((bs, in_len, gen_len, step, blk))

    profiler.profile_batch(configs, skip_existing=not args.no_skip_existing)

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
