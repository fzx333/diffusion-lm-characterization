# PyTorch Profiler Trace Metrics Extraction Tool

This script extracts comprehensive performance metrics from PyTorch profiler traces for both **diffusion language models** (e.g., LLaDA) and **autoregressive language models** (e.g., LLaMA, GPT).

## Features

- **Automatic model type detection** (diffusion vs autoregressive)
- **Comprehensive kernel categorization** (GEMM, Attention, Elementwise, Reduction, Softmax, Memory, Normalization, Other)
- **CPU overhead analysis** with top operations breakdown
- **Layer-wise kernel attribution** using timestamp-based hierarchical analysis
- **Prefill vs Decode phase separation** for autoregressive models
- **Memory transfer operations** tracking (H2D, D2H, D2D)
- **JSON output** with structured, hierarchical metrics

## Usage

### Basic Usage

```bash
python extract_trace_metrics.py <trace_file.json>
```

### Example

```bash
python extract_trace_metrics.py llada_8b_instruct_bs1_in128_out128_steps2_blk128_bfloat16.json
```

### Output

The script creates a JSON file with the pattern `<input_name>_metrics.json` containing all extracted metrics.

Example output files:
- `llada_8b_instruct_bs1_in128_out128_steps2_blk128_bfloat16_metrics.json`
- `meta_llama_3_8b_instruct_bs1_in128_out2_metrics.json`

## Output JSON Structure

The output JSON contains the following sections:

```json
{
  "metadata": {
    "trace_file": "...",
    "device_properties": {...},
    "cuda_version": "...",
    ...
  },
  
  "configuration": {
    "batch_size": 1,
    "input_length": 128,
    "output_length": 128,
    "num_denoising_steps": 2,  // For diffusion models only
    "precision": "bfloat16",
    "device": "NVIDIA H100 NVL 93GB"
  },
  
  "model_type": "diffusion",  // or "autoregressive"
  
  "performance_summary": {
    "total_time_ms": 97.81,
    "gpu_kernel_time_ms": 33.88,
    "cpu_op_time_ms": 209.34,
    "cuda_runtime_time_ms": 12.66,
    "gpu_utilization_pct": 34.6,
    "num_kernels": 3726,
    "num_cpu_ops": 15370,
    "tokens_per_second": 2617.3,
    "ms_per_token": 0.38
  },
  
  "kernel_breakdown": {
    "GEMM": {
      "count": 128,
      "total_time_ms": 2.69,
      "avg_time_us": 21.04,
      "percent_of_gpu_time": 7.9
    },
    "Elementwise": {...},
    "Attention": {...},
    "Reduction": {...},
    "Softmax": {...},
    "Memory": {...},
    "Normalization": {...},
    "Other": {...}
  },
  
  "memory_operations": {
    "memory_copies": {
      "host_to_device": {
        "count": 5,
        "total_time_ms": 0.12
      },
      "device_to_host": {...},
      "device_to_device": {...}
    },
    "memory_sets": {
      "count": 2,
      "total_time_ms": 0.05
    }
  },
  
  "cpu_overhead": {
    "total_cpu_op_time_ms": 209.34,
    "total_cuda_runtime_time_ms": 12.66,
    "num_cpu_ops": 15370,
    "num_cuda_runtime_calls": 3337,
    "avg_kernel_launch_overhead_us": 3.8,
    "top_operations": [
      {
        "name": "aten::linear",
        "count": 900,
        "total_time_ms": 37.14,
        "avg_time_us": 41.3
      },
      // ... top 20 operations
    ],
    "cuda_runtime_breakdown": {
      "cudaLaunchKernel": {...},
      "cudaMemcpyAsync": {...},
      ...
    }
  },
  
  "layer_breakdown": {
    "layer_statistics": {
      "LlamaDecoderLayer": {
        "count": 64,
        "total_time_ms": 125.22,
        "avg_time_ms": 1.96,
        "min_time_ms": 1.37,
        "max_time_ms": 7.02
      }
    },
    "per_layer_details": [
      {
        "layer_name": "nn.Module: LlamaDecoderLayer_0",
        "duration_ms": 7.02,
        "num_kernels": 55,
        "kernel_breakdown": {
          "GEMM": {"count": 2, "time_ms": 0.042},
          "Elementwise": {"count": 40, "time_ms": 0.164},
          ...
        }
      },
      // ... all layers
    ]
  },
  
  // For autoregressive models only:
  "prefill_phase": {
    "total_time_ms": 85.44,
    "num_layers_invoked": 32,
    "gpu_kernel_time_ms": 11.20,
    "num_kernels": 1816,
    "cpu_op_time_ms": 133.65,
    "kernel_breakdown": {...}
  },
  
  "decode_phase": {
    "total_time_ms": 47.66,
    "num_layers_invoked": 34,
    "num_decode_steps": 1,
    "gpu_kernel_time_ms": 10.52,
    "num_kernels": 2077,
    "avg_time_per_token_ms": 47.66,
    "kernel_breakdown": {...}
  }
}
```

## Metrics Explained

### Overall Performance Metrics

- **total_time_ms**: End-to-end inference time from user annotation
- **gpu_kernel_time_ms**: Sum of all CUDA kernel execution times
- **cpu_op_time_ms**: Sum of all PyTorch CPU operation times
- **cuda_runtime_time_ms**: Time spent in CUDA runtime API calls
- **gpu_utilization_pct**: Percentage of total time spent in GPU kernels
- **tokens_per_second**: Throughput in tokens/sec
- **ms_per_token**: Average latency per token

### Kernel Breakdown

Kernels are automatically categorized into:

1. **GEMM/GEMV**: Matrix multiplication kernels (cutlass, ampere, etc.)
2. **Attention**: Attention computation kernels (Flash Attention, FMHA, etc.)
3. **Elementwise**: Element-wise operations (activations, arithmetic, type conversions)
4. **Reduction**: Reduction operations (sum, max, etc.)
5. **Softmax**: Softmax kernels
6. **Normalization**: LayerNorm, RMSNorm, BatchNorm kernels
7. **Memory**: Memory copy, concatenation, gather/scatter operations
8. **Other**: Unclassified or specialized kernels

For each category:
- **count**: Number of kernel launches
- **total_time_ms**: Total time in milliseconds
- **avg_time_us**: Average time per kernel in microseconds
- **percent_of_gpu_time**: Percentage of total GPU time

### CPU Overhead

- **total_cpu_op_time_ms**: Total time in PyTorch CPU operations
- **top_operations**: Top 20 CPU operations by total duration
- **cuda_runtime_breakdown**: Breakdown of CUDA runtime API calls
- **avg_kernel_launch_overhead_us**: Average overhead per kernel launch

### Layer Breakdown

- **layer_statistics**: Aggregated statistics per layer type
- **per_layer_details**: Detailed metrics for each individual layer invocation
  - Includes kernel breakdown for each layer
  - Shows which kernels are executed within each transformer block

### Prefill vs Decode (Autoregressive Only)

For autoregressive models, the script automatically separates:

- **Prefill phase**: Processing input tokens (parallel, compute-bound)
- **Decode phase**: Generating output tokens (sequential, memory-bound)

Each phase includes:
- Total time
- Number of layers invoked
- GPU kernel time and breakdown
- CPU operation time
- Average time per decode step (decode phase only)

## Model Type Detection

The script automatically detects model type by:

1. Searching for model-specific keywords in event names (LLaDA, Llama, GPT, etc.)
2. Analyzing layer invocation patterns (multiple passes → autoregressive)

You can verify the detected type in the console output and JSON results.

## Layer-Kernel Association Method

The script uses **timestamp-based hierarchical analysis**:

1. Identifies all `nn.Module` markers in the trace
2. For each module, finds all kernels with timestamps within the module's timespan
3. Builds a hierarchical attribution of kernels to layers
4. Aggregates statistics per layer type

This allows you to see:
- Which operations are most expensive in each layer
- Kernel distribution across different layers
- Layer-by-layer performance characteristics

## Prefill vs Decode Separation Method

For autoregressive models:

1. Identifies all decoder layer invocations
2. Counts unique layer indices (e.g., Layer_0, Layer_1, ..., Layer_31)
3. First N invocations (where N = number of unique layers) = Prefill
4. Remaining invocations = Decode
5. Uses the timestamp boundary to separate all events (kernels, CPU ops)

## Configuration Parsing

The script automatically extracts configuration from trace annotation names:

Pattern: `MODEL_GENERATE::model_name_bs<batch_size>_in<input_len>_out<output_len>_steps<steps>_blk<block>_<precision>`

Example: `LLADA_GENERATE::llada_8b_instruct_bs1_in128_out128_steps2_blk128_bfloat16`

Extracted:
- batch_size: 1
- input_length: 128
- output_length: 128
- num_denoising_steps: 2
- block_size: 128
- precision: bfloat16

## Requirements

- Python 3.6+
- No external dependencies (uses only standard library)

## Example Analysis Workflow

```bash
# Extract metrics from trace
python extract_trace_metrics.py my_model_trace.json

# Output: my_model_trace_metrics.json

# Load and analyze in Python
import json
with open('my_model_trace_metrics.json', 'r') as f:
    metrics = json.load(f)

# Get overall performance
print(f"Total time: {metrics['performance_summary']['total_time_ms']:.2f} ms")
print(f"GPU utilization: {metrics['performance_summary']['gpu_utilization_pct']:.1f}%")

# Analyze kernel distribution
for kernel_type, info in metrics['kernel_breakdown'].items():
    print(f"{kernel_type}: {info['percent_of_gpu_time']:.1f}% of GPU time")

# Compare prefill vs decode (if autoregressive)
if 'prefill_phase' in metrics:
    prefill_time = metrics['prefill_phase']['total_time_ms']
    decode_time = metrics['decode_phase']['total_time_ms']
    print(f"Prefill: {prefill_time:.2f} ms, Decode: {decode_time:.2f} ms")
```

## Tested Configurations

This script has been tested with:

- **LLaDA 8B Instruct** (Diffusion model)
  - Configuration: bs1, in128, out128, steps2, bfloat16
  - Device: NVIDIA H100 NVL 94GB

- **LLaMA3 8B Instruct** (Autoregressive model)
  - Configuration: bs1, in128, out2
  - Device: NVIDIA H100 NVL 94GB

## Notes

- The script handles read-only input directories by writing output to `/mnt/user-data/outputs`
- Memory operations are tracked but typically represent <1% of total time
- The "Other" kernel category should be investigated further for model-specific optimizations
- CPU overhead often dominates for small batch sizes - consider batching for better GPU utilization

## Troubleshooting

### Issue: "Read-only file system" error
**Solution**: The script automatically detects this and writes to `/mnt/user-data/outputs/`

### Issue: Model type detected as "unknown"
**Solution**: Check that your trace contains recognizable model names or decoder layer markers

### Issue: Prefill/decode separation not found
**Solution**: This is only available for autoregressive models. Verify model type detection.

### Issue: Layer breakdown is empty
**Solution**: Ensure your trace includes `nn.Module` markers. Profile with `record_shapes=True` and `with_stack=True`.

## Contributing

To extend the kernel categorization, modify the `categorize_kernel()` method to add more patterns.

To add new metrics, modify the `analyze()` method to extract and include additional information.

## License

This script is provided as-is for research purposes.