#!/usr/bin/env python3
"""
PyTorch Profiler Script for LLaDA (Discrete Diffusion Language Model)

This script profiles inference performance of LLaDA models with configurable
parameters including batch size, input length, output length, diffusion steps,
and block length.

Features:
- Configurable profiling parameters (batch size, input/output length, steps, block_length)
- Warm-up runs before profiling
- Automatic trace file naming and organization
- Skip existing traces to avoid redundant profiling
- Multi-GPU support via device_map
- Comprehensive metadata tracking
- Wall-clock timing and throughput metrics
"""

import os
import time
import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import numpy as np
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from torch.profiler import profile, ProfilerActivity, schedule


# ==================== LLaDA Generation Functions ====================

def add_gumbel_noise(logits, temperature):
    """Add Gumbel noise for sampling diversity."""
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def get_num_transfer_tokens(mask_index, steps):
    """Calculate number of tokens to unmask at each step."""
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(mask_num.size(0), steps, device=mask_index.device, dtype=torch.int64) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    return num_transfer_tokens


@torch.no_grad()
def generate(model, prompt, attention_mask=None, steps=128, gen_length=128, block_length=128, temperature=0.,
             cfg_scale=0., remasking='low_confidence', mask_id=126336, logits_eos_inf=False, confidence_eos_eot_inf=False):
    """
    LLaDA discrete diffusion generation with iterative denoising.
    
    Args:
        model: LLaDA model
        prompt: Input token IDs
        attention_mask: Attention mask for input
        steps: Number of diffusion steps
        gen_length: Total generation length
        block_length: Block size for generation
        temperature: Temperature for Gumbel noise
        cfg_scale: Classifier-free guidance scale
        remasking: Remasking strategy ('low_confidence' or 'random')
        mask_id: Token ID for mask token
        logits_eos_inf: Whether to set EOS logits to -inf
        confidence_eos_eot_inf: Whether to set EOS/EOT confidence to -inf
    
    Returns:
        Generated token IDs
    """
    x = torch.full((prompt.shape[0], prompt.shape[1] + gen_length), mask_id, dtype=torch.long).to(model.device)
    x[:, :prompt.shape[1]] = prompt.clone()

    if attention_mask is not None:
        attention_mask = torch.cat(
            [attention_mask,
             torch.ones((prompt.shape[0], gen_length), dtype=attention_mask.dtype, device=model.device)],
            dim=-1
        )

    prompt_index = (x != mask_id)

    assert gen_length % block_length == 0
    num_blocks = gen_length // block_length

    assert steps % num_blocks == 0
    steps = steps // num_blocks

    for num_block in range(num_blocks):
        block_mask_index = (
            x[:, prompt.shape[1] + num_block * block_length: prompt.shape[1] + (num_block + 1) * block_length:] == mask_id
        )
        num_transfer_tokens = get_num_transfer_tokens(block_mask_index, steps)

        for i in range(steps):
            mask_index = (x == mask_id)

            if cfg_scale > 0.:
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                if attention_mask is not None:
                    attention_mask_ = torch.cat([attention_mask, attention_mask], dim=0)
                logits = model(x_, attention_mask=attention_mask_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x, attention_mask=attention_mask).logits

            if logits_eos_inf:
                logits[:, :, 126081] = -torch.inf

            logits_with_noise = add_gumbel_noise(logits, temperature=temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)

            if confidence_eos_eot_inf:
                logits_with_noise[:, :, 126081] = logits[:, :, 126348] = -torch.inf

            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.squeeze(torch.gather(p, dim=-1, index=torch.unsqueeze(x0, -1)), -1)
            elif remasking == 'random':
                x0_p = torch.rand((x0.shape[0], x0.shape[1]), device=x0.device)
            else:
                raise NotImplementedError(remasking)

            x0_p[:, prompt.shape[1] + (num_block + 1) * block_length:] = -np.inf

            x0 = torch.where(mask_index, x0, x)
            confidence = torch.where(mask_index, x0_p, -np.inf)

            transfer_index = torch.zeros_like(x0, dtype=torch.bool, device=x0.device)
            for j in range(confidence.shape[0]):
                _, select_index = torch.topk(confidence[j], k=num_transfer_tokens[j, i])
                transfer_index[j, select_index] = True
            x[transfer_index] = x0[transfer_index]

    return x


# ==================== LLaDA Profiler Class ====================

class LLaDAProfiler:
    """Profiler for LLaDA discrete diffusion model inference."""
    
    def __init__(
        self,
        model_name: str,
        output_dir: str = "./profile_traces_llada",
        num_gpus: int = 1,
        use_device_map: bool = False,
        dtype: str = "bfloat16",
        warmup_runs: int = 3,
        trust_remote_code: bool = True,
        temperature: float = 0.0,
        cfg_scale: float = 0.0,
        remasking: str = 'low_confidence',
        mask_id: int = 126336,
        use_flash_attention_2: bool = False
    ):
        """
        Initialize the LLaDA profiler.
        
        Args:
            model_name: Hugging Face model name or path (e.g., "GSAI-ML/LLaDA-8B-Instruct")
            output_dir: Directory to save profile traces
            num_gpus: Number of GPUs to use (only relevant if use_device_map=True)
            use_device_map: Whether to use device_map="auto" for multi-GPU
            dtype: Data type for model ("float16", "bfloat16", "float32")
            warmup_runs: Number of warmup runs before profiling
            trust_remote_code: Whether to trust remote code when loading model
            temperature: Temperature for Gumbel noise (0.0 for deterministic)
            cfg_scale: Classifier-free guidance scale (0.0 to disable)
            remasking: Remasking strategy ('low_confidence' or 'random')
            mask_id: Token ID for mask token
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
        
        # LLaDA-specific parameters
        self.temperature = temperature
        self.cfg_scale = cfg_scale
        self.remasking = remasking
        self.mask_id = mask_id
        self.use_flash_attention_2 = use_flash_attention_2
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
        """Load the LLaDA model and tokenizer."""
        print(f"Loading LLaDA model: {self.model_name}")
        print(f"Using dtype: {self.dtype}")
        print(f"Multi-GPU (device_map): {self.use_device_map}")
        print(f"Trust remote code: {self.trust_remote_code}")

        # Configure PyTorch SDPA backend for Flash Attention control
        if self.use_flash_attention_2:
            # Enable Flash Attention, disable others
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(False)
            print("  → Enabled Flash Attention backend")
        else:
            # Disable Flash Attention, use math (eager) implementation
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            print("  → Using eager (math) backend")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code
        )
        
        # Set padding side to left (common for decoder models)
        if self.tokenizer.padding_side != "left":
            self.tokenizer.padding_side = "left"
        
        # Validate mask token
        assert self.tokenizer.pad_token_id != self.mask_id, \
            f"Pad token ID {self.tokenizer.pad_token_id} conflicts with mask ID {self.mask_id}"
        
        # Load model with appropriate device configuration
        if self.use_device_map:
            print(f"Loading model with device_map='auto' across {self.num_gpus} GPU(s)")
            self.model = AutoModel.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                device_map="auto",
                max_memory={i: "75GiB" for i in range(self.num_gpus)},  # Adjust as needed
                trust_remote_code=self.trust_remote_code
            )
        else:
            print("Loading model on single GPU (cuda:0)")
            self.model = AutoModel.from_pretrained(
                self.model_name,
                dtype=self.dtype,
                trust_remote_code=self.trust_remote_code
            )
            self.model = self.model.to("cuda:0")
        
        self.model.eval()
        self.max_seq_len = getattr(self.model.config, 'max_position_embeddings', None) or getattr(self.model.config, 'max_sequence_length', None) or getattr(self.model.config, 'max_length', 2048)
        print(f"Max sequence length: {self.max_seq_len}")
        print("Model loaded successfully!\n")
    
    def generate_dummy_input(self, input_length: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate dummy input tokens of specified length.
        Uses single token repetition for exact length control.
        
        Args:
            input_length: Desired number of input tokens
            batch_size: Batch size
            
        Returns:
            Tuple of (input_ids, attention_mask)
        """
        # Pick a neutral English token (not EOS/PAD/MASK)
        probe_text = "the"
        probe_ids = self.tokenizer.encode(probe_text, add_special_tokens=False)
        
        assert len(probe_ids) > 0, "Tokenizer returned empty encoding"
        filler_id = probe_ids[0]
        
        # Sanity check: ensure filler is not a special token
        special_ids = {
            self.tokenizer.eos_token_id,
            self.tokenizer.pad_token_id,
            self.tokenizer.bos_token_id if hasattr(self.tokenizer, 'bos_token_id') else None,
            self.mask_id
        }
        special_ids.discard(None)
        assert filler_id not in special_ids, f"Chosen filler token {filler_id} is special!"
        
        # Create input with exact length
        # device = "cuda:0" if not self.use_device_map else self.model.device
        hf_device_map = getattr(self.model, "hf_device_map", None)
        device = hf_device_map.get("model.embed_tokens", "cuda:0") if hf_device_map else "cuda:0"
        input_ids = torch.full((batch_size, input_length), filler_id, dtype=torch.long, device=device)
        attention_mask = torch.ones((batch_size, input_length), dtype=torch.long, device=device)
        
        return input_ids, attention_mask
    
    def warmup(
        self,
        input_length: int,
        output_length: int,
        batch_size: int,
        steps: int,
        block_length: int
    ):
        """
        Perform warmup runs to stabilize GPU state.
        
        Args:
            input_length: Input sequence length
            output_length: Output sequence length
            batch_size: Batch size
            steps: Number of diffusion steps
            block_length: Block length for generation
        """
        print(f"  Running {self.warmup_runs} warmup iterations...")
        
        # Import SDPA backend control
        from torch.nn.attention import sdpa_kernel, SDPBackend
        
        for i in range(self.warmup_runs):
            input_ids, attention_mask = self.generate_dummy_input(input_length, batch_size)
            
            # Enforce SDPA backend choice during warmup
            if self.use_flash_attention_2:
                backend_context = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
            else:
                backend_context = sdpa_kernel(SDPBackend.MATH)
            
            with backend_context:
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=self.dtype):
                    _ = generate(
                        self.model,
                        input_ids,
                        attention_mask,
                        steps=steps,
                        gen_length=output_length,
                        block_length=block_length,
                        temperature=self.temperature,
                        cfg_scale=self.cfg_scale,
                        remasking=self.remasking,
                        mask_id=self.mask_id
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
        output_length: int,
        steps: int,
        block_length: int
    ) -> str:
        """
        Generate trace filename based on configuration.
        
        Args:
            batch_size: Batch size
            input_length: Input sequence length
            output_length: Output sequence length
            steps: Number of diffusion steps
            block_length: Block length
            
        Returns:
            Trace filename
        """
        filename = (
            f"{self.model_short_name}_"
            f"bs{batch_size}_"
            f"in{input_length}_"
            f"out{output_length}_"
            f"steps{steps}_"
            f"blk{block_length}_"
            f"{self.dtype_str}"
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
        steps: int,
        block_length: int,
        skip_existing: bool = True
    ) -> bool:
        """
        Profile a single inference configuration.
        
        Args:
            batch_size: Batch size
            input_length: Input sequence length
            output_length: Output sequence length (gen_length)
            steps: Number of diffusion steps
            block_length: Block length for generation
            skip_existing: Whether to skip if trace already exists
            
        Returns:
            True if profiling was performed, False if skipped
        """
        # Validate parameters
        if output_length % block_length != 0:
            print(f"⏭️  Skipping: output_length {output_length} not divisible by block_length {block_length}")
            return False
        
        num_blocks = output_length // block_length
        if steps % num_blocks != 0:
            print(f"⏭️  Skipping: steps {steps} not divisible by num_blocks {num_blocks}")
            return False
        
        trace_name = self.get_trace_filename(batch_size, input_length, output_length, steps, block_length)
        
        # Check if trace already exists
        if skip_existing and self.trace_exists(trace_name):
            print(f"⏭️  Skipping (trace exists): {trace_name}")
            return False
        
        print(f"\n{'='*80}", flush=True)
        print(f"Profiling Configuration:")
        print(f"  Model: {self.model_name}")
        print(f"  Batch Size: {batch_size}")
        print(f"  Input Length: {input_length}")
        print(f"  Output Length: {output_length}")
        print(f"  Steps: {steps}")
        print(f"  Block Length: {block_length}")
        print(f"  Trace: {trace_name}")
        print(f"{'='*80}", flush=True)
        
        # Warmup
        self.warmup(input_length, output_length, batch_size, steps, block_length)
        
        # Prepare input
        input_ids, attention_mask = self.generate_dummy_input(input_length, batch_size)
        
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
                with torch.profiler.record_function(f"LLADA_GENERATE::{trace_name}"):
                    # Time only the active profiling step
                    if step == 3:  # Active step
                        t0 = time.time()
                    
                    # Enforce SDPA backend choice during generation
                    from torch.nn.attention import sdpa_kernel, SDPBackend
                    
                    if self.use_flash_attention_2:
                        # Force Flash Attention only
                        backend_context = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
                    else:
                        # Force Math (eager) only
                        backend_context = sdpa_kernel(SDPBackend.MATH)
                    
                    with backend_context:
                        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=self.dtype):
                            _ = generate(
                                self.model,
                                input_ids,
                                attention_mask,
                                steps=steps,
                                gen_length=output_length,
                                block_length=block_length,
                                temperature=self.temperature,
                                cfg_scale=self.cfg_scale,
                                remasking=self.remasking,
                                mask_id=self.mask_id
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
            "steps": steps,
            "block_length": block_length,
            "num_gpus": self.num_gpus,
            "use_device_map": self.use_device_map,
            "dtype": str(self.dtype),
            "temperature": self.temperature,
            "cfg_scale": self.cfg_scale,
            "remasking": self.remasking,
            "mask_id": self.mask_id,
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
        configs: List[Tuple[int, int, int, int, int]],
        skip_existing: bool = True
    ):
        """
        Profile multiple configurations.
        
        Args:
            configs: List of (batch_size, input_length, output_length, steps, block_length) tuples
            skip_existing: Whether to skip existing traces
        """
        total = len(configs)
        completed = 0
        skipped = 0
        
        print(f"\n{'='*80}")
        print(f"Starting Batch Profiling")
        print(f"Total configurations: {total}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*80}\n")
        
        for i, (batch_size, input_length, output_length, steps, block_length) in enumerate(configs, 1):
            print(f"\n[{i}/{total}] Processing configuration...")
            
            profiled = self.profile_inference(
                batch_size=batch_size,
                input_length=input_length,
                output_length=output_length,
                steps=steps,
                block_length=block_length,
                skip_existing=skip_existing
            )
            
            if profiled:
                completed += 1
            else:
                skipped += 1
        
        # Summary
        print(f"\n{'='*80}")
        print(f"Batch Profiling Summary")
        print(f"{'='*80}")
        print(f"Total configurations: {total}")
        print(f"Completed: {completed}")
        print(f"Skipped: {skipped}")
        print(f"Output directory: {self.output_dir}")
        print(f"{'='*80}\n")


# ==================== CLI ====================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Profile LLaDA discrete diffusion model inference with PyTorch Profiler"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="GSAI-ML/LLaDA-8B-Instruct",
        help="Hugging Face model name or path (default: GSAI-ML/LLaDA-8B-Instruct)"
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
        default=[128, 512, 1024],
        help="List of output lengths (gen_length) to profile (default: 128 512 1024)"
    )
    
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[128, 512, 1024],
        help="List of diffusion steps to profile (default: 128 512 1024)"
    )
    
    parser.add_argument(
        "--block_lengths",
        type=int,
        nargs="+",
        default=[128],
        help="List of block lengths to profile (default: 128)"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./profile_traces_llada",
        help="Directory to save profile traces (default: ./profile_traces_llada)"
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
        default=True,
        help="Trust remote code when loading model (default: True for LLaDA)"
    )
    
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature for Gumbel noise (default: 0.0 for deterministic)"
    )
    
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=0.0,
        help="Classifier-free guidance scale (default: 0.0 to disable)"
    )
    
    parser.add_argument(
        "--remasking",
        type=str,
        choices=["low_confidence", "random"],
        default="low_confidence",
        help="Remasking strategy (default: low_confidence)"
    )
    
    parser.add_argument(
        "--mask_id",
        type=int,
        default=126336,
        help="Token ID for mask token (default: 126336)"
    )

    parser.add_argument(
        "--use_flash_attention_2",
        action="store_true",
        help="Enable Flash Attention 2"
    )
    
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    
    # Disable tokenizer parallelism to avoid warnings
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Create profiler
    profiler = LLaDAProfiler(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_gpus=args.num_gpus,
        use_device_map=args.use_device_map,
        dtype=args.dtype,
        warmup_runs=args.warmup_runs,
        trust_remote_code=args.trust_remote_code,
        temperature=args.temperature,
        cfg_scale=args.cfg_scale,
        remasking=args.remasking,
        mask_id=args.mask_id,
        use_flash_attention_2=args.use_flash_attention_2
    )
    
    # Generate all configurations (Cartesian product)
    configs = []
    for bs in args.batch_sizes:
        for in_len in args.input_lengths:
            for out_len in args.output_lengths:
                if in_len + out_len > profiler.max_seq_len:
                    print(f"⏭️  Skipping (exceeds max_seq_len={profiler.max_seq_len}): "
                          f"input={in_len}, output={out_len}, total={in_len + out_len}")
                    continue
                for step in args.steps:
                    if step > out_len:
                        print(f"⏭️  Skipping (steps {step} > output length {out_len})")
                        continue
                    for block_len in args.block_lengths:
                        configs.append((bs, in_len, out_len, step, block_len))
    
    # Profile all configurations
    profiler.profile_batch(
        configs=configs,
        skip_existing=not args.no_skip_existing
    )


if __name__ == "__main__":
    main()