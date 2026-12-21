# LLM Profiler - PyTorch Profiler for Hugging Face Models

A comprehensive profiling tool for Hugging Face LLMs using PyTorch Profiler with support for configurable batch sizes, input/output lengths, and multi-GPU setups.

## Features

✅ **Flexible Configuration**: Specify batch sizes, input lengths, and output lengths  
✅ **Warm-up Runs**: Automatic warm-up before profiling for stable results  
✅ **Smart Trace Naming**: Auto-generated trace names including model, batch size, and lengths  
✅ **Skip Existing Traces**: Avoid redundant profiling by checking for existing traces  
✅ **Multi-GPU Support**: Use `device_map="auto"` for model parallelism  
✅ **Dummy Input Generation**: Controlled input length using random English words  
✅ **Comprehensive Metadata**: JSON metadata files for each profile trace  
✅ **Memory Profiling**: Track both compute and memory usage  

## Requirements

```bash
pip install torch transformers accelerate
```

For Llama models, you may also need:
```bash
pip install sentencepiece protobuf
```

## Basic Usage

### Single Configuration

```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 \
    --input_lengths 512 \
    --output_lengths 128 \
    --output_dir ./traces
```

### Multiple Configurations (Grid Search)

```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 8 \
    --input_lengths 128 512 1024 2048 \
    --output_lengths 128 256 512 \
    --output_dir ./profile_traces
```

This will profile all combinations: 4 batch sizes × 4 input lengths × 3 output lengths = 48 configurations

### Multi-GPU Profiling

```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 4 \
    --input_lengths 512 1024 \
    --output_lengths 256 \
    --use_device_map \
    --num_gpus 2 \
    --output_dir ./traces_multigpu
```

### Using Different Data Types

```bash
# BFloat16 (recommended for newer GPUs)
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 \
    --input_lengths 512 \
    --output_lengths 128 \
    --dtype bfloat16

# Float32 (for maximum precision, slower)
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 \
    --input_lengths 512 \
    --output_lengths 128 \
    --dtype float32
```

## Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model_name` | str | **required** | Hugging Face model name or path |
| `--batch_sizes` | int+ | `1 2 4` | List of batch sizes to profile |
| `--input_lengths` | int+ | `128 512 1024` | List of input token lengths |
| `--output_lengths` | int+ | `128 256` | List of output token lengths (max_new_tokens) |
| `--output_dir` | str | `./profile_traces` | Directory to save traces |
| `--num_gpus` | int | `1` | Number of GPUs (requires `--use_device_map`) |
| `--use_device_map` | flag | `False` | Enable device_map="auto" for multi-GPU |
| `--dtype` | str | `float16` | Model dtype: `float16`, `bfloat16`, `float32` |
| `--warmup_runs` | int | `3` | Number of warmup iterations |
| `--no_skip_existing` | flag | `False` | Re-profile even if trace exists |
| `--use_flash_attention_2` | flag | `True` | Enable flash attention |
## Output Structure

```
profile_traces/
├── meta_llama_3_8b_instruct_bs1_in128_out128.json
├── meta_llama_3_8b_instruct_bs1_in128_out128_metadata.json
├── meta_llama_3_8b_instruct_bs1_in512_out128.json
├── meta_llama_3_8b_instruct_bs1_in512_out128_metadata.json
├── meta_llama_3_8b_instruct_bs2_in128_out256.json
├── meta_llama_3_8b_instruct_bs2_in128_out256_metadata.json
└── ...
```

### Trace Files

- **`.json` files**: Chrome trace format viewable in `chrome://tracing` or TensorBoard
- **`_metadata.json` files**: Configuration metadata for each profiling run

### Example Metadata

```json
{
  "model_name": "meta-llama/Meta-Llama-3-8B-Instruct",
  "batch_size": 1,
  "input_length": 512,
  "output_length": 128,
  "num_gpus": 1,
  "use_device_map": false,
  "dtype": "torch.float16",
  "trace_file": "meta_llama_3_8b_instruct_bs1_in512_out128.json"
}
```

## Viewing Profile Traces

### Chrome Tracing (Recommended)

1. Open Chrome/Chromium browser
2. Navigate to `chrome://tracing`
3. Click "Load" and select your `.json` trace file
4. Explore the timeline visualization

### TensorBoard

```bash
# Install TensorBoard with PyTorch Profiler plugin
pip install tensorboard torch-tb-profiler

# View traces
tensorboard --logdir=./profile_traces
```

## Multi-GPU Notes

### Device Map Strategy

When using `--use_device_map`, the model layers are automatically distributed across available GPUs using Hugging Face Accelerate's `device_map="auto"`.

**Important Limitations:**
- PyTorch Profiler may not capture all cross-GPU communication perfectly
- Profiling focuses on the active operations on each device
- For detailed multi-GPU analysis, consider profiling individual device activities

### vs. vLLM Parallelism

| Feature | Hugging Face Transformers | vLLM |
|---------|---------------------------|------|
| **Tensor Parallelism** | ❌ Not natively supported | ✅ Supported |
| **Pipeline Parallelism** | ❌ Not natively supported | ✅ Supported |
| **Model Parallelism** | ✅ Via `device_map="auto"` | ✅ Supported |
| **Use Case** | General-purpose inference | High-throughput serving |

For true tensor/pipeline parallelism, consider using:
- **vLLM** for production serving
- **DeepSpeed-Inference** for advanced parallelism
- **Megatron-LM** for training-scale parallelism

## Performance Tips

### 1. Choose Appropriate Batch Size

```bash
# Start small and increase
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 8 16 \
    --input_lengths 512 \
    --output_lengths 128
```

Watch for OOM (Out of Memory) errors and reduce batch size accordingly.

### 2. Profile Representative Workloads

Focus on input/output lengths that match your actual use case:

```bash
# For chatbot applications (shorter responses)
--input_lengths 512 1024 --output_lengths 128 256

# For long-form generation
--input_lengths 2048 4096 --output_lengths 512 1024
```

### 3. Use BFloat16 on Modern GPUs

```bash
--dtype bfloat16  # Better numerical stability than float16
```

### 4. Adjust Warmup Runs

```bash
--warmup_runs 5  # Increase for more stable results
--warmup_runs 1  # Decrease for faster profiling (less accurate)
```

## Example Workflow

### 1. Quick Test

```bash
# Profile a single configuration to verify setup
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 \
    --input_lengths 128 \
    --output_lengths 64 \
    --output_dir ./test_trace
```

### 2. Comprehensive Profiling

```bash
# Profile multiple configurations for analysis
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 \
    --input_lengths 128 512 1024 \
    --output_lengths 128 256 \
    --output_dir ./comprehensive_traces \
    --warmup_runs 5
```

### 3. Resume Interrupted Profiling

```bash
# Re-run the same command - existing traces will be skipped
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 \
    --input_lengths 128 512 1024 \
    --output_lengths 128 256 \
    --output_dir ./comprehensive_traces
# Skipped traces will be indicated with ⏭️
```

### 4. Force Re-profiling

```bash
# Re-profile all configurations even if traces exist
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 \
    --input_lengths 128 512 1024 \
    --output_lengths 128 256 \
    --output_dir ./comprehensive_traces \
    --no_skip_existing
```

## Troubleshooting

### Out of Memory (OOM)

**Solution 1**: Reduce batch size
```bash
--batch_sizes 1 2  # Instead of 1 2 4 8
```

**Solution 2**: Use gradient checkpointing (modify script)
```python
model.gradient_checkpointing_enable()
```

**Solution 3**: Use multi-GPU
```bash
--use_device_map --num_gpus 2
```

### Slow Profiling

**Solution 1**: Reduce warmup runs
```bash
--warmup_runs 1
```

**Solution 2**: Profile fewer configurations
```bash
--batch_sizes 1 --input_lengths 512 --output_lengths 128
```

### Model Loading Issues

**For gated models (Llama 3)**:
```bash
# Login to Hugging Face
huggingface-cli login

# Or set token
export HF_TOKEN="your_token_here"
```

## Advanced: Programmatic Usage

```python
from llm_profiler import LLMProfiler

# Initialize profiler
profiler = LLMProfiler(
    model_name="meta-llama/Meta-Llama-3-8B-Instruct",
    output_dir="./my_traces",
    num_gpus=1,
    use_device_map=False,
    dtype="float16",
    warmup_runs=3
)

# Profile specific configurations
configs = [
    (1, 512, 128),   # (batch_size, input_length, output_length)
    (2, 512, 128),
    (4, 1024, 256),
]

profiler.profile_batch(configs, skip_existing=True)
```

## Contributing & Issues

Feel free to modify the script to suit your needs:
- Add support for other generation parameters (temperature, top_p, etc.)
- Implement custom input generation strategies
- Add support for different profiling schedules
- Export additional profiling statistics

## License

This script is provided as-is for research and development purposes.
