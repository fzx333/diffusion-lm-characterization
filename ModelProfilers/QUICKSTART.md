# Quick Start Guide

Get started profiling your Hugging Face LLMs in 3 simple steps!

## Prerequisites

1. **Python 3.8+** installed
2. **CUDA-capable GPU** with drivers installed
3. **Hugging Face account** (for gated models like Llama 3)

## Step 1: Installation

```bash
# Clone or download the profiler scripts
cd /path/to/llm_profiler

# Install dependencies
pip install -r requirements.txt

# For Llama models, login to Hugging Face
huggingface-cli login
# Paste your HF token when prompted
```

## Step 2: Quick Test

Run a minimal test to verify everything works:

```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 \
    --input_lengths 128 \
    --output_lengths 64 \
    --output_dir ./test_trace
```

**Expected output:**
```
Loading model: meta-llama/Meta-Llama-3-8B-Instruct
Using dtype: torch.float16
Multi-GPU (device_map): False
Loading model on single GPU (cuda:0)
Model loaded successfully!

================================================================================
Starting Batch Profiling
Total configurations: 1
Output directory: ./test_trace
================================================================================

[1/1] Processing configuration...
================================================================================
Profiling Configuration:
  Model: meta-llama/Meta-Llama-3-8B-Instruct
  Batch Size: 1
  Input Length: 128
  Output Length: 64
  Trace: meta_llama_3_8b_instruct_bs1_in128_out64
================================================================================
  Running 3 warmup iterations...
  Warmup completed!
  Starting profiling...
  ✅ Profiling completed!
  Trace saved to: ./test_trace/meta_llama_3_8b_instruct_bs1_in128_out64.json
```

## Step 3: View Your Profile

### Option A: Chrome Tracing (Recommended)

1. Open Chrome browser
2. Go to `chrome://tracing`
3. Click "Load"
4. Select: `./test_trace/meta_llama_3_8b_instruct_bs1_in128_out64.json`
5. Explore the timeline!

### Option B: TensorBoard

```bash
pip install tensorboard torch-tb-profiler
tensorboard --logdir=./test_trace
# Open http://localhost:6006 in your browser
```

## Next Steps

### Profile Multiple Configurations

```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 \
    --input_lengths 128 512 1024 \
    --output_lengths 128 256 \
    --output_dir ./comprehensive_traces
```

This profiles 3 × 3 × 2 = **18 configurations**.

### Analyze Your Traces

```bash
# List all traces
python trace_analyzer.py ./comprehensive_traces --list

# Generate summary
python trace_analyzer.py ./comprehensive_traces --summary

# Export to CSV
python trace_analyzer.py ./comprehensive_traces --export results.csv

# Check for missing configs
python trace_analyzer.py ./comprehensive_traces \
    --check-missing "1,2,4" "128,512,1024" "128,256"
```

### Use Pre-configured Scenarios

```bash
# Edit example_scenarios.sh and uncomment a scenario
nano example_scenarios.sh

# Run it
./example_scenarios.sh
```

## Common Use Cases

### 1. Chatbot Optimization
Profile typical chatbot workloads:
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 \
    --input_lengths 256 512 1024 \
    --output_lengths 64 128 256 \
    --output_dir ./chatbot_profiles
```

### 2. Batch Processing
Find optimal batch size for throughput:
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 8 16 32 \
    --input_lengths 512 \
    --output_lengths 128 \
    --output_dir ./batch_optimization
```

### 3. Long-Form Generation
Profile article/story generation:
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 \
    --input_lengths 1024 2048 \
    --output_lengths 512 1024 2048 \
    --output_dir ./longform_profiles
```

### 4. Multi-GPU Scaling
Test model parallelism:
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 4 8 \
    --input_lengths 512 1024 \
    --output_lengths 256 \
    --use_device_map \
    --num_gpus 2 \
    --output_dir ./multigpu_profiles
```

## Understanding Trace Files

Each profiling run generates two files:

1. **`{config}.json`** - Chrome trace format
   - View in chrome://tracing
   - Contains detailed timing, memory, kernel launches
   - Can be large (100MB - 1GB+)

2. **`{config}_metadata.json`** - Configuration metadata
   ```json
   {
     "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
     "batch_size": 1,
     "input_length": 512,
     "output_length": 128,
     "num_gpus": 1,
     "use_device_map": false,
     "dtype": "torch.float16"
   }
   ```

## What to Look for in Traces

### Key Metrics

1. **Kernel Duration** - Time spent in CUDA kernels
2. **Memory Allocation** - Peak memory usage
3. **CPU Overhead** - Time spent in Python/C++
4. **Kernel Launch Gap** - Time between kernel launches (should be minimal)

### Common Patterns

- **High batch size** → Better GPU utilization, higher throughput
- **Long sequences** → More memory, potentially lower throughput
- **FP16/BF16** → 2x faster than FP32, lower memory
- **Multi-GPU** → Can handle larger models, may have communication overhead

## Tips for Success

### ✅ Do's

- Start with small configs to verify setup
- Use `--warmup_runs 3` or more for stable results
- Profile the configs you'll actually use in production
- Keep trace files organized by use case
- Use BFloat16 on modern GPUs (A100, H100)

### ❌ Don'ts

- Don't profile too many configs at once (start small)
- Don't ignore OOM errors (reduce batch size)
- Don't use Float32 unless necessary (slower, more memory)
- Don't profile with debug mode enabled
- Don't compare traces from different GPU types directly

## Getting Help

- **Troubleshooting**: See `TROUBLESHOOTING.md`
- **Detailed docs**: See `README.md`
- **Examples**: See `example_scenarios.sh`

## One-Liner Examples

```bash
# Minimal test
python llm_profiler.py --model_name "meta-llama/Meta-Llama-3-8B-Instruct" --batch_sizes 1 --input_lengths 128 --output_lengths 64

# Production workload
python llm_profiler.py --model_name "meta-llama/Meta-Llama-3-8B-Instruct" --batch_sizes 1 2 4 --input_lengths 512 1024 --output_lengths 128 256

# Multi-GPU
python llm_profiler.py --model_name "meta-llama/Meta-Llama-3-8B-Instruct" --batch_sizes 4 8 --input_lengths 512 --output_lengths 256 --use_device_map --num_gpus 2

# High throughput
python llm_profiler.py --model_name "meta-llama/Meta-Llama-3-8B-Instruct" --batch_sizes 8 16 32 --input_lengths 256 --output_lengths 64 --dtype bfloat16
```

Happy profiling! 🚀
