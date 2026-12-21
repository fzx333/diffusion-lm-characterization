#!/usr/bin/env python3
"""
PyTorch Profiler Script for LLaDA 2.0/2.1 Models (100B MoE)

This script profiles LLaDA 2.0/2.1 models which use AutoModelForCausalLM
with built-in diffusion generation supporting steps and block_length parameters.

Features:
- Compatible with LLaDA 2.0/2.1 (100B-A6B, 16B-A1B models)
- Configurable diffusion parameters (steps, block_length, gen_length)
- Flash Attention control via SDPA backends
- Comprehensive profiling and metadata tracking
- DeepSpeed tensor parallelism (launch with: deepspeed --num_gpus N profile_llada2.py ...)
"""

import os
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.profiler import profile, ProfilerActivity, schedule


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()

def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0

def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1

def is_main_process() -> bool:
    return get_rank() == 0

def print_rank0(*args, **kwargs):
    """Print only on rank 0 to avoid duplicated console output."""
    if is_main_process():
        print(*args, **kwargs)


# ---------------------------------------------------------------------------
# Profiler class
# ---------------------------------------------------------------------------

class LLaDA2Profiler:
    """Profiler for LLaDA 2.0/2.1 diffusion models with DeepSpeed TP support."""

    def __init__(
        self,
        model_name: str,
        output_dir: str = "./profile_traces_llada2",
        num_gpus: int = 1,
        use_device_map: bool = False,
        dtype: str = "bfloat16",
        warmup_runs: int = 3,
        trust_remote_code: bool = True,
        use_flash_attention_2: bool = False,
        temperature: float = 0.0,
        eos_early_stop: bool = True,
        use_deepspeed: bool = False,
        ds_inject_kernels: bool = False,
    ):
        """
        Initialize the LLaDA 2.0/2.1 profiler.

        Args:
            model_name: Hugging Face model name (e.g., "inclusionAI/LLaDA2.0-flash")
            output_dir: Directory to save profile traces
            num_gpus: Number of GPUs to use (ignored when launched via deepspeed launcher;
                      world_size is determined by the launcher in that case)
            use_device_map: Whether to use device_map="auto" for naive multi-GPU spreading.
                            Mutually exclusive with use_deepspeed.
            dtype: Data type for model ("float16", "bfloat16", "float32")
            warmup_runs: Number of warmup runs before profiling
            trust_remote_code: Whether to trust remote code (required for LLaDA 2)
            use_flash_attention_2: Whether to use Flash Attention 2
            temperature: Temperature for generation
            eos_early_stop: Whether to enable early stopping at EOS
            use_deepspeed: Wrap model with DeepSpeed inference engine for tensor parallelism.
            ds_inject_kernels: Pass replace_with_kernel_inject=True to DeepSpeed.
                               Enables fused DS kernels for standard attention layers but
                               may break custom/MoE layers — start with False.
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir = self.output_dir / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

        # When launched via `deepspeed --num_gpus N`, world_size is set by the
        # launcher; use that if available, otherwise fall back to the CLI arg.
        self.num_gpus = get_world_size() if is_distributed() else num_gpus

        self.use_device_map = use_device_map
        self.use_deepspeed = use_deepspeed
        self.ds_inject_kernels = ds_inject_kernels
        self.warmup_runs = warmup_runs
        self.trust_remote_code = trust_remote_code
        self.use_flash_attention_2 = use_flash_attention_2
        self.temperature = temperature
        self.eos_early_stop = eos_early_stop

        if use_deepspeed and use_device_map:
            raise ValueError(
                "--use_deepspeed and --use_device_map are mutually exclusive. "
                "DeepSpeed manages device placement itself."
            )

        # Set dtype
        self.dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.dtype = self.dtype_map.get(dtype, torch.bfloat16)
        self.dtype_str = dtype

        # Extract model name for file naming
        self.model_short_name = model_name.split("/")[-1].replace("-", "_").lower()

        # Local rank — which GPU this process owns
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # Load model and tokenizer
        self._load_model()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_model(self):
        """Load the LLaDA 2.0/2.1 model and tokenizer."""
        print_rank0(f"Loading LLaDA 2.0/2.1 model: {self.model_name}")
        print_rank0(f"Using dtype: {self.dtype}")
        print_rank0(f"DeepSpeed tensor parallel: {self.use_deepspeed}")
        print_rank0(f"  TP degree (world_size): {self.num_gpus}")
        print_rank0(f"  DS kernel injection: {self.ds_inject_kernels}")
        print_rank0(f"Multi-GPU device_map: {self.use_device_map}")
        print_rank0(f"Trust remote code: {self.trust_remote_code}")
        print_rank0(f"Flash Attention 2: {self.use_flash_attention_2}")

        # Configure PyTorch SDPA backend
        if self.use_flash_attention_2:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(False)
            print_rank0("  → Enabled Flash Attention backend")
        else:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            print_rank0("  → Using eager (math) backend")

        # Load tokenizer (all ranks need it for device detection)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
        )

        # ------------------------------------------------------------------
        # Load base model
        # ------------------------------------------------------------------
        if self.use_deepspeed:
            # With DeepSpeed TP each rank loads the full model onto CPU first;
            # DeepSpeed then shards and moves weights to the correct GPU.
            # Using `low_cpu_mem_usage=True` + meta device avoids doubling RAM.
            print_rank0(
                "Loading model to CPU (DeepSpeed will shard across GPUs)..."
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                trust_remote_code=self.trust_remote_code,
                low_cpu_mem_usage=True,
            )
            self._wrap_with_deepspeed()

        elif self.use_device_map:
            print_rank0(
                f"Loading model with device_map='auto' across {self.num_gpus} GPU(s)"
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                device_map="auto",
                max_memory={i: "75GiB" for i in range(self.num_gpus)},
                trust_remote_code=self.trust_remote_code,
            )

        else:
            print_rank0("Loading model on single GPU (cuda:0)")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=self.dtype,
                trust_remote_code=self.trust_remote_code,
            )
            self.model = self.model.to("cuda:0")

        self.model.eval()
        self.max_seq_len = self.model.config.max_position_embeddings
        print_rank0(f"Max sequence length: {self.max_seq_len}")
        print_rank0("Model loaded successfully!\n")

    def _wrap_with_deepspeed(self):
        """Wrap the loaded model with the DeepSpeed inference engine."""
        try:
            import deepspeed
        except ImportError as e:
            raise ImportError(
                "DeepSpeed is not installed. Run: pip install deepspeed"
            ) from e

        print_rank0(
            f"Initialising DeepSpeed inference engine "
            f"(mp_size={self.num_gpus}, inject_kernels={self.ds_inject_kernels})..."
        )

        # dtype mapping for DeepSpeed
        ds_dtype_map = {
            torch.float16: torch.float16,
            torch.bfloat16: torch.bfloat16,
            torch.float32: torch.float32,
        }

        ds_engine = deepspeed.init_inference(
            model=self.model,
            # mp_size is the tensor-parallel degree — must equal world_size
            # when launched with `deepspeed --num_gpus N`.
            mp_size=self.num_gpus,
            dtype=ds_dtype_map.get(self.dtype, torch.bfloat16),
            # replace_with_kernel_inject=True fuses DS-optimised attention kernels.
            # Set to False (default here) for safety with LLaDA2's custom layers.
            replace_with_kernel_inject=self.ds_inject_kernels,
        )

        # DeepSpeed wraps the model; unwrap to preserve the custom .generate() API.
        self.model = ds_engine.module
        print_rank0("DeepSpeed engine initialised.")

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _get_input_device(self) -> str:
        """Return the device that should receive input tensors on this rank."""
        if self.use_deepspeed:
            # Each rank owns local_rank after DeepSpeed sharding
            return f"cuda:{self.local_rank}"
        hf_device_map = getattr(self.model, "hf_device_map", None)
        if hf_device_map:
            return str(hf_device_map.get("model.embed_tokens", "cuda:0"))
        return "cuda:0"

    def generate_dummy_input(self, input_length: int, batch_size: int) -> torch.Tensor:
        """Generate dummy input tokens of specified length."""
        probe_text = "the"
        probe_ids = self.tokenizer.encode(probe_text, add_special_tokens=False)
        assert len(probe_ids) > 0, "Tokenizer returned empty encoding"
        filler_id = probe_ids[0]

        device = self._get_input_device()
        input_ids = torch.full(
            (batch_size, input_length), filler_id, dtype=torch.long, device=device
        )
        return input_ids

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    def warmup(
        self,
        input_length: int,
        gen_length: int,
        batch_size: int,
        steps: int,
        block_length: int,
    ):
        """Perform warmup runs."""
        print_rank0(f"  Running {self.warmup_runs} warmup iterations...")

        from torch.nn.attention import sdpa_kernel, SDPBackend

        for i in range(self.warmup_runs):
            input_ids = self.generate_dummy_input(input_length, batch_size)

            if self.use_flash_attention_2:
                backend_context = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
            else:
                backend_context = sdpa_kernel(SDPBackend.MATH)

            with backend_context:
                with torch.no_grad():
                    _ = self.model.generate(
                        inputs=input_ids,
                        gen_length=gen_length,
                        block_length=block_length,
                        steps=steps,
                        temperature=self.temperature,
                        eos_early_stop=self.eos_early_stop,
                    )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()

        print_rank0("  Warmup completed!")

    # ------------------------------------------------------------------
    # Trace naming / existence
    # ------------------------------------------------------------------

    def get_trace_filename(
        self,
        batch_size: int,
        input_length: int,
        gen_length: int,
        steps: int,
        block_length: int,
    ) -> str:
        tp_suffix = f"_tp{self.num_gpus}" if self.use_deepspeed else ""
        filename = (
            f"{self.model_short_name}_"
            f"bs{batch_size}_"
            f"in{input_length}_"
            f"gen{gen_length}_"
            f"steps{steps}_"
            f"blk{block_length}_"
            f"{self.dtype_str}"
            f"{tp_suffix}"
        )
        return filename

    def trace_exists(self, trace_name: str) -> bool:
        trace_path = self.traces_dir / f"{trace_name}.json"
        return trace_path.exists()

    # ------------------------------------------------------------------
    # Core profiling
    # ------------------------------------------------------------------

    def profile_inference(
        self,
        batch_size: int,
        input_length: int,
        gen_length: int,
        steps: int,
        block_length: int,
        skip_existing: bool = True,
    ) -> bool:
        """Profile a single inference configuration."""
        trace_name = self.get_trace_filename(
            batch_size, input_length, gen_length, steps, block_length
        )

        if skip_existing and self.trace_exists(trace_name):
            print_rank0(f"⏭️  Skipping (trace exists): {trace_name}")
            return False

        print_rank0(f"\n{'='*80}", flush=True)
        print_rank0(f"Profiling Configuration:")
        print_rank0(f"  Model: {self.model_name}")
        print_rank0(f"  Batch Size: {batch_size}")
        print_rank0(f"  Input Length: {input_length}")
        print_rank0(f"  Gen Length: {gen_length}")
        print_rank0(f"  Steps: {steps}")
        print_rank0(f"  Block Length: {block_length}")
        print_rank0(f"  TP degree: {self.num_gpus}")
        print_rank0(f"  Trace: {trace_name}")
        print_rank0(f"{'='*80}", flush=True)

        # Warmup
        self.warmup(input_length, gen_length, batch_size, steps, block_length)

        # Prepare input
        input_ids = self.generate_dummy_input(input_length, batch_size)

        # Profile
        print_rank0("  Starting profiling...")

        prof_schedule = schedule(
            skip_first=2,
            wait=0,
            warmup=1,
            active=1,
            repeat=1,
        )

        trace_path = str(self.traces_dir / trace_name)
        wall_time = 0.0

        from torch.nn.attention import sdpa_kernel, SDPBackend

        # Only rank 0 writes traces; other ranks still participate in the
        # forward passes (required for TP collectives) but don't write files.
        def on_trace_ready(p):
            if is_main_process():
                p.export_chrome_trace(f"{trace_path}.json")

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=prof_schedule,
            on_trace_ready=on_trace_ready,
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True,
        ) as prof:
            for step in range(4):
                with torch.profiler.record_function(
                    f"LLADA2_GENERATE::{trace_name}"
                ):
                    if step == 3:
                        t0 = time.time()

                    if self.use_flash_attention_2:
                        backend_context = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
                    else:
                        backend_context = sdpa_kernel(SDPBackend.MATH)

                    with backend_context:
                        with torch.no_grad():
                            _ = self.model.generate(
                                inputs=input_ids,
                                gen_length=gen_length,
                                block_length=block_length,
                                steps=steps,
                                temperature=self.temperature,
                                eos_early_stop=self.eos_early_stop,
                            )

                    if step == 3:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        wall_time = time.time() - t0

                prof.step()

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

        # Save metadata (rank 0 only)
        if is_main_process():
            total_tokens = input_length + gen_length
            throughput = total_tokens / wall_time if wall_time > 0 else 0

            metadata = {
                "model_name": self.model_name,
                "batch_size": batch_size,
                "input_length": input_length,
                "gen_length": gen_length,
                "steps": steps,
                "block_length": block_length,
                "num_gpus": self.num_gpus,
                "use_device_map": self.use_device_map,
                "use_deepspeed": self.use_deepspeed,
                "ds_inject_kernels": self.ds_inject_kernels,
                "dtype": str(self.dtype),
                "temperature": self.temperature,
                "eos_early_stop": self.eos_early_stop,
                "use_flash_attention_2": self.use_flash_attention_2,
                "trace_file": f"{trace_name}.json",
                "wall_time_seconds": wall_time,
                "throughput_tokens_per_sec": throughput,
                "total_tokens": total_tokens,
            }

            metadata_path = self.metadata_dir / f"{trace_name}_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            print_rank0(f"  ✅ Profiling completed!")
            print_rank0(f"  Wall time: {wall_time:.4f}s")
            print_rank0(f"  Throughput: {throughput:.2f} tokens/sec")
            print_rank0(f"  Trace saved to: {trace_path}.json")
            print_rank0(f"  Metadata saved to: {metadata_path}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return True

    # ------------------------------------------------------------------
    # Batch profiling
    # ------------------------------------------------------------------

    def profile_batch(
        self,
        configs: List[Tuple[int, int, int, int, int]],
        skip_existing: bool = True,
    ):
        """Profile multiple configurations."""
        total = len(configs)
        completed = 0
        skipped = 0

        print_rank0(f"\n{'='*80}")
        print_rank0(f"Starting Batch Profiling")
        print_rank0(f"Total configurations: {total}")
        print_rank0(f"Output directory: {self.output_dir}")
        print_rank0(f"{'='*80}\n")

        for i, (batch_size, input_length, gen_length, steps, block_length) in enumerate(
            configs, 1
        ):
            print_rank0(f"\n[{i}/{total}] Processing configuration...")

            profiled = self.profile_inference(
                batch_size=batch_size,
                input_length=input_length,
                gen_length=gen_length,
                steps=steps,
                block_length=block_length,
                skip_existing=skip_existing,
            )

            if profiled:
                completed += 1
            else:
                skipped += 1

        print_rank0(f"\n{'='*80}")
        print_rank0(f"Batch Profiling Summary")
        print_rank0(f"{'='*80}")
        print_rank0(f"Total configurations: {total}")
        print_rank0(f"Completed: {completed}")
        print_rank0(f"Skipped: {skipped}")
        print_rank0(f"Output directory: {self.output_dir}")
        print_rank0(f"{'='*80}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Profile LLaDA 2.0/2.1 diffusion models"
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="inclusionAI/LLaDA2.0-flash",
        help="Hugging Face model name (default: inclusionAI/LLaDA2.0-flash)",
    )
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="List of batch sizes (default: 1 2 4)",
    )
    parser.add_argument(
        "--input_lengths",
        type=int,
        nargs="+",
        default=[128, 512, 1024],
        help="List of input lengths (default: 128 512 1024)",
    )
    parser.add_argument(
        "--gen_lengths",
        type=int,
        nargs="+",
        default=[128, 256, 512],
        help="List of generation lengths (default: 128 256 512)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[32, 128, 256],
        help="List of diffusion steps (default: 32 128 256)",
    )
    parser.add_argument(
        "--block_lengths",
        type=int,
        nargs="+",
        default=[32],
        help="List of block lengths (default: 32)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./profile_traces_llada2",
        help="Directory to save traces (default: ./profile_traces_llada2)",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help=(
            "Number of GPUs for single-process modes (device_map). "
            "Ignored when launched via `deepspeed --num_gpus N`."
        ),
    )
    parser.add_argument(
        "--use_device_map",
        action="store_true",
        help="Use device_map='auto' for naive multi-GPU layer spreading (mutually exclusive with --use_deepspeed)",
    )
    parser.add_argument(
        "--use_deepspeed",
        action="store_true",
        help=(
            "Enable DeepSpeed tensor parallelism. "
            "Must be launched with: deepspeed --num_gpus N profile_llada2.py --use_deepspeed ..."
        ),
    )
    parser.add_argument(
        "--ds_inject_kernels",
        action="store_true",
        help=(
            "Pass replace_with_kernel_inject=True to DeepSpeed for fused kernels. "
            "May break custom/MoE layers — use with caution."
        ),
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
        help="Model data type (default: bfloat16)",
    )
    parser.add_argument(
        "--warmup_runs",
        type=int,
        default=3,
        help="Number of warmup runs (default: 3)",
    )
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="Re-profile even if trace exists",
    )
    parser.add_argument(
        "--use_flash_attention_2",
        action="store_true",
        help="Enable Flash Attention 2 (if not set, uses eager mode)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature (default: 0.0)",
    )
    parser.add_argument(
        "--no_eos_early_stop",
        action="store_true",
        help="Disable early stopping at EOS",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # Initialise the process group when DeepSpeed has set the env vars.
    # DeepSpeed's launcher sets RANK, LOCAL_RANK, WORLD_SIZE automatically.
    if args.use_deepspeed:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")

    profiler = LLaDA2Profiler(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_gpus=args.num_gpus,
        use_device_map=args.use_device_map,
        dtype=args.dtype,
        warmup_runs=args.warmup_runs,
        trust_remote_code=True,
        use_flash_attention_2=args.use_flash_attention_2,
        temperature=args.temperature,
        eos_early_stop=not args.no_eos_early_stop,
        use_deepspeed=args.use_deepspeed,
        ds_inject_kernels=args.ds_inject_kernels,
    )

    # Build config list
    configs = []
    for bs in args.batch_sizes:
        for in_len in args.input_lengths:
            for gen_len in args.gen_lengths:
                if in_len + gen_len > profiler.max_seq_len:
                    print_rank0(
                        f"⏭️  Skipping (exceeds max_seq_len={profiler.max_seq_len}): "
                        f"input={in_len}, output={gen_len}, total={in_len + gen_len}"
                    )
                    continue
                for step in args.steps:
                    if step > gen_len:
                        print_rank0(
                            f"⏭️  Skipping (steps {step} > generation length {gen_len})"
                        )
                        continue
                    for block_len in args.block_lengths:
                        configs.append((bs, in_len, gen_len, step, block_len))

    profiler.profile_batch(
        configs=configs,
        skip_existing=not args.no_skip_existing,
    )

    # Clean shutdown
    if is_distributed():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()