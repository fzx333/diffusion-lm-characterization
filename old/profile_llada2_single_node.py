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
"""

import os
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.profiler import profile, ProfilerActivity, schedule


class LLaDA2Profiler:
    """Profiler for LLaDA 2.0/2.1 diffusion models."""
    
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
        eos_early_stop: bool = True
    ):
        """
        Initialize the LLaDA 2.0/2.1 profiler.
        
        Args:
            model_name: Hugging Face model name (e.g., "inclusionAI/LLaDA2.0-flash")
            output_dir: Directory to save profile traces
            num_gpus: Number of GPUs to use
            use_device_map: Whether to use device_map="auto" for multi-GPU
            dtype: Data type for model ("float16", "bfloat16", "float32")
            warmup_runs: Number of warmup runs before profiling
            trust_remote_code: Whether to trust remote code (required for LLaDA 2)
            use_flash_attention_2: Whether to use Flash Attention 2
            temperature: Temperature for generation
            eos_early_stop: Whether to enable early stopping at EOS
        """
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir = self.output_dir / "traces"
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir = self.output_dir / "metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.num_gpus = num_gpus
        self.use_device_map = use_device_map
        self.warmup_runs = warmup_runs
        self.trust_remote_code = trust_remote_code
        self.use_flash_attention_2 = use_flash_attention_2
        self.temperature = temperature
        self.eos_early_stop = eos_early_stop
        
        # Set dtype
        self.dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32
        }
        self.dtype = self.dtype_map.get(dtype, torch.bfloat16)
        self.dtype_str = dtype
        
        # Extract model name for file naming
        self.model_short_name = model_name.split("/")[-1].replace("-", "_").lower()
        
        # Load model and tokenizer
        self._load_model()
    
    def _load_model(self):
        """Load the LLaDA 2.0/2.1 model and tokenizer."""
        print(f"Loading LLaDA 2.0/2.1 model: {self.model_name}")
        print(f"Using dtype: {self.dtype}")
        print(f"Multi-GPU (device_map): {self.use_device_map}")
        print(f"Trust remote code: {self.trust_remote_code}")
        print(f"Flash Attention 2: {self.use_flash_attention_2}")
        
        # Configure PyTorch SDPA backend for Flash Attention control
        if self.use_flash_attention_2:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(False)
            print("  → Enabled Flash Attention backend")
        else:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            print("  → Using eager (math) backend")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code
        )
        
        # Load model
        if self.use_device_map:
            print(f"Loading model with device_map='auto' across {self.num_gpus} GPU(s)")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                device_map="auto",
                max_memory={i: "90GiB" for i in range(self.num_gpus)},
                trust_remote_code=self.trust_remote_code
            )
        else:
            print("Loading model on single GPU (cuda:0)")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                trust_remote_code=self.trust_remote_code
            )
            self.model = self.model.to("cuda:0")
        
        self.model.eval()
        self.max_seq_len = self.model.config.max_position_embeddings
        print(f"Max sequence length: {self.max_seq_len}")
        print("Model loaded successfully!\n")
    
    def generate_dummy_input(self, input_length: int, batch_size: int) -> torch.Tensor:
        """
        Generate dummy input tokens of specified length.
        
        Args:
            input_length: Desired number of input tokens
            batch_size: Batch size
            
        Returns:
            Input tensor of token IDs
        """
        # Use a single token repeated for exact length control
        probe_text = "the"
        probe_ids = self.tokenizer.encode(probe_text, add_special_tokens=False)
        
        assert len(probe_ids) > 0, "Tokenizer returned empty encoding"
        filler_id = probe_ids[0]
        
        # Create input with exact length
        hf_device_map = getattr(self.model, "hf_device_map", None)
        device = hf_device_map.get("model.embed_tokens", "cuda:0") if hf_device_map else "cuda:0"
        input_ids = torch.full((batch_size, input_length), filler_id, dtype=torch.long, device=device)
        
        return input_ids
    
    def warmup(
        self,
        input_length: int,
        gen_length: int,
        batch_size: int,
        steps: int,
        block_length: int
    ):
        """Perform warmup runs."""
        print(f"  Running {self.warmup_runs} warmup iterations...")
        
        from torch.nn.attention import sdpa_kernel, SDPBackend
        
        for i in range(self.warmup_runs):
            input_ids = self.generate_dummy_input(input_length, batch_size)
            
            # Enforce SDPA backend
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
                        eos_early_stop=self.eos_early_stop
                    )
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        
        print("  Warmup completed!")
    
    def get_trace_filename(
        self,
        batch_size: int,
        input_length: int,
        gen_length: int,
        steps: int,
        block_length: int
    ) -> str:
        """Generate trace filename."""
        filename = (
            f"{self.model_short_name}_"
            f"bs{batch_size}_"
            f"in{input_length}_"
            f"gen{gen_length}_"
            f"steps{steps}_"
            f"blk{block_length}_"
            f"{self.dtype_str}"
        )
        return filename
    
    def trace_exists(self, trace_name: str) -> bool:
        """Check if trace already exists."""
        trace_path = self.traces_dir / f"{trace_name}.json"
        return trace_path.exists()
    
    def profile_inference(
        self,
        batch_size: int,
        input_length: int,
        gen_length: int,
        steps: int,
        block_length: int,
        skip_existing: bool = True
    ) -> bool:
        """Profile a single inference configuration."""
        trace_name = self.get_trace_filename(batch_size, input_length, gen_length, steps, block_length)
        
        if skip_existing and self.trace_exists(trace_name):
            print(f"⏭️  Skipping (trace exists): {trace_name}")
            return False
        
        print(f"\n{'='*80}", flush=True)
        print(f"Profiling Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  Batch Size: {batch_size}")
        print(f"  Input Length: {input_length}")
        print(f"  Gen Length: {gen_length}")
        print(f"  Steps: {steps}")
        print(f"  Block Length: {block_length}")
        print(f"  Trace: {trace_name}")
        print(f"{'='*80}", flush=True)
        
        # Warmup
        self.warmup(input_length, gen_length, batch_size, steps, block_length)
        
        # Prepare input
        input_ids = self.generate_dummy_input(input_length, batch_size)
        
        # Profile
        print("  Starting profiling...")
        
        prof_schedule = schedule(
            skip_first=2,
            wait=0,
            warmup=1,
            active=1,
            repeat=1
        )
        
        trace_path = str(self.traces_dir / trace_name)
        wall_time = 0.0
        
        from torch.nn.attention import sdpa_kernel, SDPBackend
        
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=prof_schedule,
            on_trace_ready=lambda p: p.export_chrome_trace(f"{trace_path}.json"),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True
        ) as prof:
            for step in range(4):
                with torch.profiler.record_function(f"LLADA2_GENERATE::{trace_name}"):
                    if step == 3:
                        t0 = time.time()
                    
                    # Enforce SDPA backend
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
                                eos_early_stop=self.eos_early_stop
                            )
                    
                    if step == 3:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        wall_time = time.time() - t0
                
                prof.step()
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        
        # Save metadata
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
            "dtype": str(self.dtype),
            "temperature": self.temperature,
            "eos_early_stop": self.eos_early_stop,
            "use_flash_attention_2": self.use_flash_attention_2,
            "trace_file": f"{trace_name}.json",
            "wall_time_seconds": wall_time,
            "throughput_tokens_per_sec": throughput,
            "total_tokens": total_tokens
        }
        
        metadata_path = self.metadata_dir / f"{trace_name}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  ✅ Profiling completed!")
        print(f"  Wall time: {wall_time:.4f}s")
        print(f"  Throughput: {throughput:.2f} tokens/sec")
        print(f"  Trace saved to: {trace_path}.json")
        print(f"  Metadata saved to: {metadata_path}")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True
    
    def profile_batch(
        self,
        configs: List[Tuple[int, int, int, int, int]],
        skip_existing: bool = True
    ):
        """Profile multiple configurations."""
        total = len(configs)
        completed = 0
        skipped = 0
        
        print(f"\n{'='*80}")
        print(f"Starting Batch Profiling")
        print(f"Total configurations: {total}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*80}\n")
        
        for i, (batch_size, input_length, gen_length, steps, block_length) in enumerate(configs, 1):
            print(f"\n[{i}/{total}] Processing configuration...")
            
            profiled = self.profile_inference(
                batch_size=batch_size,
                input_length=input_length,
                gen_length=gen_length,
                steps=steps,
                block_length=block_length,
                skip_existing=skip_existing
            )
            
            if profiled:
                completed += 1
            else:
                skipped += 1
        
        print(f"\n{'='*80}")
        print(f"Batch Profiling Summary")
        print(f"{'='*80}")
        print(f"Total configurations: {total}")
        print(f"Completed: {completed}")
        print(f"Skipped: {skipped}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*80}\n")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Profile LLaDA 2.0/2.1 diffusion models"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="inclusionAI/LLaDA2.0-flash",
        help="Hugging Face model name (default: inclusionAI/LLaDA2.0-flash)"
    )
    
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="List of batch sizes (default: 1 2 4)"
    )
    
    parser.add_argument(
        "--input_lengths",
        type=int,
        nargs="+",
        default=[128, 512, 1024],
        help="List of input lengths (default: 128 512 1024)"
    )
    
    parser.add_argument(
        "--gen_lengths",
        type=int,
        nargs="+",
        default=[128, 256, 512],
        help="List of generation lengths (default: 128 256 512)"
    )
    
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[32, 128, 256],
        help="List of diffusion steps (default: 32 128 256)"
    )
    
    parser.add_argument(
        "--block_lengths",
        type=int,
        nargs="+",
        default=[32],
        help="List of block lengths (default: 32)"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./profile_traces_llada2",
        help="Directory to save traces (default: ./profile_traces_llada2)"
    )
    
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs (default: 1)"
    )
    
    parser.add_argument(
        "--use_device_map",
        action="store_true",
        help="Use device_map='auto' for multi-GPU"
    )
    
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
        help="Model data type (default: bfloat16)"
    )
    
    parser.add_argument(
        "--warmup_runs",
        type=int,
        default=3,
        help="Number of warmup runs (default: 3)"
    )
    
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="Re-profile even if trace exists"
    )
    
    parser.add_argument(
        "--use_flash_attention_2",
        action="store_true",
        help="Enable Flash Attention 2 (if not set, uses eager mode)"
    )
    
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature (default: 0.0)"
    )
    
    parser.add_argument(
        "--no_eos_early_stop",
        action="store_true",
        help="Disable early stopping at EOS"
    )
    
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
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
        eos_early_stop=not args.no_eos_early_stop
    )
    
    # Generate all configurations
    configs = []
    for bs in args.batch_sizes:
        for in_len in args.input_lengths:
            for gen_len in args.gen_lengths:
                if in_len + gen_len > profiler.max_seq_len:
                    print(f"⏭️  Skipping (exceeds max_seq_len={profiler.max_seq_len}): "
                          f"input={in_len}, output={gen_len}, total={in_len + gen_len}")
                    continue
                for step in args.steps:
                    if step > gen_len:
                        print(f"⏭️  Skipping (steps {step} > generation length {gen_len})")
                        continue
                    for block_len in args.block_lengths:
                        configs.append((bs, in_len, gen_len, step, block_len))
    
    profiler.profile_batch(
        configs=configs,
        skip_existing=not args.no_skip_existing
    )


if __name__ == "__main__":
    main()