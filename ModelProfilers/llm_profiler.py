#!/usr/bin/env env python3
"""
PyTorch Profiler Script for Hugging Face LLM Inference

This script profiles inference performance of Hugging Face LLMs (e.g., Llama 3 8B Instruct)
with configurable input length, output length, and batch size parameters.

Features:
- Configurable profiling parameters (batch size, input/output length)
- Warm-up runs before profiling
- Automatic trace file naming and organization
- Skip existing traces to avoid redundant profiling
- Multi-GPU support via device_map
- Dummy input generation for controlled input lengths
"""

import os
import json
import argparse
import time
from pathlib import Path
from typing import List, Dict, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.profiler import profile, ProfilerActivity, schedule


# ==================== Configuration ====================


class LLMProfiler:
    """Profiler for Hugging Face LLM inference."""
    
    def __init__(
        self,
        model_name: str,
        output_dir: str = "./profile_traces",
        num_gpus: int = 1,
        use_device_map: bool = False,
        dtype: str = "bfloat16",
        warmup_runs: int = 3,
        trust_remote_code: bool = False,
        use_flash_attention_2: bool = False
    ):
        """
        Initialize the LLM profiler.
        
        Args:
            model_name: Hugging Face model name or path (e.g., "meta-llama/Meta-Llama-3-8B-Instruct")
            output_dir: Directory to save profile traces
            num_gpus: Number of GPUs to use (only relevant if use_device_map=True)
            use_device_map: Whether to use device_map="auto" for multi-GPU
            dtype: Data type for model ("float16", "bfloat16", "float32")
            warmup_runs: Number of warmup runs before profiling
            trust_remote_code: Whether to trust remote code when loading model
            use_flash_attention_2: Whether to use Flash Attention 2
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
        # Set dtype
        self.dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32
        }
        self.dtype = self.dtype_map.get(dtype, torch.bfloat16)
        
        # Extract model name for file naming
        self.model_short_name = model_name.split("/")[-1].replace("-", "_").lower()
        
        # Load model and tokenizer
        self._load_model()
        
    def _load_model(self):
        """Load the model and tokenizer."""
        print(f"Loading model: {self.model_name}")
        print(f"Using dtype: {self.dtype}")
        print(f"Multi-GPU (device_map): {self.use_device_map}")
        print(f"Trust remote code: {self.trust_remote_code}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with appropriate device configuration
        if self.use_device_map:
            print(f"Loading model with device_map='auto' across {self.num_gpus} GPU(s)")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                device_map="auto",
                max_memory={i: "75GiB" for i in range(self.num_gpus)},  # Adjust as needed
                trust_remote_code=self.trust_remote_code,
                attn_implementation="flash_attention_2" if self.use_flash_attention_2 else "eager"
            )
        else:
            print("Loading model on single GPU (cuda:0)")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                trust_remote_code=self.trust_remote_code,
                attn_implementation="flash_attention_2" if self.use_flash_attention_2 else "eager"
            )
            self.model = self.model.to("cuda:0")
        
        self.model.eval()
        self.max_seq_len = self.model.config.max_position_embeddings
        print(f"Max sequence length: {self.max_seq_len}")
        print("Model loaded successfully!\n")
    
    def generate_dummy_input(self, input_length: int, batch_size: int) -> Dict[str, torch.Tensor]:
        """
        Generate dummy input tokens of specified length.
        Uses single token repetition for exact length control.

        Args:
            input_length: Desired number of input tokens
            batch_size: Batch size

        Returns:
            Dictionary containing input_ids and attention_mask
        """
        # Pick a neutral English token (not EOS/PAD/BOS)
        probe_ids = self.tokenizer.encode("the", add_special_tokens=False)
        assert len(probe_ids) > 0, "Tokenizer returned empty encoding"
        filler_id = probe_ids[0]

        # Sanity check: ensure filler is not a special token
        special_ids = {
            self.tokenizer.eos_token_id,
            self.tokenizer.pad_token_id,
            self.tokenizer.bos_token_id if hasattr(self.tokenizer, "bos_token_id") else None,
        }
        special_ids.discard(None)
        assert filler_id not in special_ids, f"Chosen filler token {filler_id} is special!"

        # Resolve target device (handles both single-GPU and device_map multi-GPU)
        hf_device_map = getattr(self.model, "hf_device_map", None)
        device = hf_device_map.get("model.embed_tokens", "cuda:0") if hf_device_map else "cuda:0"

        # Create tensors directly on the target device — exact length, no CPU→GPU copy
        input_ids = torch.full((batch_size, input_length), filler_id, dtype=torch.long, device=device)
        attention_mask = torch.ones((batch_size, input_length), dtype=torch.long, device=device)

        return {"input_ids": input_ids, "attention_mask": attention_mask}
    
    def warmup(self, input_length: int, output_length: int, batch_size: int):
        """
        Perform warmup runs to stabilize GPU state.
        
        Args:
            input_length: Input sequence length
            output_length: Output sequence length
            batch_size: Batch size
        """
        print(f"  Running {self.warmup_runs} warmup iterations...")
        
        for i in range(self.warmup_runs):
            inputs = self.generate_dummy_input(input_length, batch_size)
            
            with torch.no_grad():
                _ = self.model.generate(
                    **inputs,
                    max_new_tokens=output_length,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            
            # Clear cache
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        
        print("  Warmup completed!")
    
    def get_trace_filename(
        self,
        batch_size: int,
        input_length: int,
        output_length: int
    ) -> str:
        """
        Generate trace filename based on configuration.
        
        Args:
            batch_size: Batch size
            input_length: Input sequence length
            output_length: Output sequence length
            
        Returns:
            Trace filename
        """
        filename = (
            f"{self.model_short_name}_"
            f"bs{batch_size}_"
            f"in{input_length}_"
            f"out{output_length}"
        )
        return filename
    
    def trace_exists(self, trace_name: str) -> bool:
        """
        Check if a trace file already exists.
        
        Args:
            trace_name: Name of the trace (without extension)
            
        Returns:
            True if trace exists, False otherwise
        """
        trace_path = self.traces_dir / f"{trace_name}.json"
        return trace_path.exists()
    
    def profile_inference(
        self,
        batch_size: int,
        input_length: int,
        output_length: int,
        skip_existing: bool = True
    ) -> bool:
        """
        Profile a single inference configuration.
        
        Args:
            batch_size: Batch size
            input_length: Input sequence length
            output_length: Output sequence length (max_new_tokens)
            skip_existing: Whether to skip if trace already exists
            
        Returns:
            True if profiling was performed, False if skipped
        """
        trace_name = self.get_trace_filename(batch_size, input_length, output_length)
        
        # Check if trace already exists
        if skip_existing and self.trace_exists(trace_name):
            print(f"⏭️  Skipping (trace exists): {trace_name}")
            return False
        
        print(f"\n{'='*80}")
        print(f"Profiling Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  Batch Size: {batch_size}")
        print(f"  Input Length: {input_length}")
        print(f"  Output Length: {output_length}")
        print(f"  Trace: {trace_name}")
        print(f"{'='*80}")
        
        # Warmup
        self.warmup(input_length, output_length, batch_size)
        
        # Prepare input
        inputs = self.generate_dummy_input(input_length, batch_size)
        
        # Profile the inference
        print("  Starting profiling...")
        
        # Profiler schedule: skip first 2 warmup steps, record 1 active step
        prof_schedule = schedule(
            skip_first=2,
            wait=0,
            warmup=1,
            active=1,
            repeat=1
        )
        
        trace_path = str(self.traces_dir / trace_name)
        
        # Track wall-clock time
        wall_time = 0.0
        
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=prof_schedule,
            on_trace_ready=lambda p: p.export_chrome_trace(f"{trace_path}.json"),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True
        ) as prof:
            # Run multiple steps for the profiler schedule
            for step in range(4):  # skip_first(2) + warmup(1) + active(1)
                with torch.profiler.record_function(f"LLM_GENERATE::{trace_name}"):
                    # Time only the active profiling step
                    if step == 3:  # Active step
                        t0 = time.time()
                    
                    with torch.no_grad():
                        _ = self.model.generate(
                            **inputs,
                            max_new_tokens=output_length,
                            do_sample=False,
                            pad_token_id=self.tokenizer.pad_token_id
                        )
                    
                    if step == 3:  # Active step
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        wall_time = time.time() - t0
                
                prof.step()
                
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        
        # Save metadata
        total_tokens = input_length + output_length
        throughput = total_tokens / wall_time if wall_time > 0 else 0
        
        metadata = {
            "model_name": self.model_name,
            "batch_size": batch_size,
            "input_length": input_length,
            "output_length": output_length,
            "num_gpus": self.num_gpus,
            "use_device_map": self.use_device_map,
            "dtype": str(self.dtype),
            "trace_file": f"{trace_name}.json",
            "wall_time_seconds": wall_time,
            "throughput_tokens_per_sec": throughput,
            "total_tokens": total_tokens,
            "use_flash_attention_2": self.use_flash_attention_2
        }
        
        metadata_path = self.metadata_dir / f"{trace_name}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  ✅ Profiling completed!")
        print(f"  Wall time: {wall_time:.4f}s")
        print(f"  Throughput: {throughput:.2f} tokens/sec")
        print(f"  Trace saved to: {trace_path}.json")
        print(f"  Metadata saved to: {metadata_path}")
        
        # Clear cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return True
    
    def profile_batch(
        self,
        configs: List[Tuple[int, int, int]],
        skip_existing: bool = True
    ):
        """
        Profile multiple configurations.
        
        Args:
            configs: List of (batch_size, input_length, output_length) tuples
            skip_existing: Whether to skip existing traces
        """
        total = len(configs)
        completed = 0
        skipped = 0
        
        print(f"\n{'='*80}", flush=True)
        print(f"Starting Batch Profiling")
        print(f"Total configurations: {total}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*80}\n", flush=True)
        
        for i, (batch_size, input_length, output_length) in enumerate(configs, 1):
            print(f"\n[{i}/{total}] Processing configuration...", flush=True)
            
            profiled = self.profile_inference(
                batch_size=batch_size,
                input_length=input_length,
                output_length=output_length,
                skip_existing=skip_existing
            )
            
            if profiled:
                completed += 1
            else:
                skipped += 1
        
        # Summary
        print(f"\n{'='*80}", flush=True)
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
        description="Profile Hugging Face LLM inference with PyTorch Profiler"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Hugging Face model name or path (e.g., meta-llama/Meta-Llama-3-8B-Instruct)"
    )
    
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="List of batch sizes to profile (default: 1 2 4)"
    )
    
    parser.add_argument(
        "--input_lengths",
        type=int,
        nargs="+",
        default=[128, 512, 1024],
        help="List of input lengths to profile (default: 128 512 1024)"
    )
    
    parser.add_argument(
        "--output_lengths",
        type=int,
        nargs="+",
        default=[128, 256],
        help="List of output lengths to profile (default: 128 256)"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./profile_traces",
        help="Directory to save profile traces (default: ./profile_traces)"
    )
    
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs to use (requires --use_device_map, default: 1)"
    )
    
    parser.add_argument(
        "--use_device_map",
        action="store_true",
        help="Use device_map='auto' for multi-GPU distribution"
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
        help="Number of warmup runs before profiling (default: 3)"
    )
    
    parser.add_argument(
        "--no_skip_existing",
        action="store_true",
        help="Disable skipping existing traces (re-profile all)"
    )
    
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help="Trust remote code when loading model (required for some models)"
    )

    parser.add_argument(
    "--use_flash_attention_2",
    action="store_true",
    help="Enable Flash Attention 2 (requires flash-attn package)"
    )
    
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    
    # Create profiler
    profiler = LLMProfiler(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_gpus=args.num_gpus,
        use_device_map=args.use_device_map,
        dtype=args.dtype,
        warmup_runs=args.warmup_runs,
        trust_remote_code=args.trust_remote_code,
        use_flash_attention_2=args.use_flash_attention_2
    )
    
    configs = []
    for bs in args.batch_sizes:
        for in_len in args.input_lengths:
            for out_len in args.output_lengths:
                if in_len + out_len > profiler.max_seq_len:
                    print(f"⏭️  Skipping (exceeds max_seq_len={profiler.max_seq_len}): "
                          f"input={in_len}, output={out_len}, total={in_len + out_len}")
                    continue
                configs.append((bs, in_len, out_len))
    
    # Profile all configurations
    profiler.profile_batch(
        configs=configs,
        skip_existing=not args.no_skip_existing
    )


if __name__ == "__main__":
    main()