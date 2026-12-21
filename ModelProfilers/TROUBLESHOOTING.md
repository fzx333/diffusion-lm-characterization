# Troubleshooting Guide

## Common Issues and Solutions

### 1. Out of Memory (OOM) Errors

**Symptoms:**
```
RuntimeError: CUDA out of memory. Tried to allocate X.XX GiB
```

**Solutions:**

**A. Reduce Batch Size**
```bash
# Instead of:
--batch_sizes 1 2 4 8 16

# Try:
--batch_sizes 1 2 4
```

**B. Reduce Sequence Lengths**
```bash
# Instead of:
--input_lengths 2048 4096 --output_lengths 1024

# Try:
--input_lengths 512 1024 --output_lengths 256
```

**C. Use Multi-GPU Distribution**
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 \
    --input_lengths 512 \
    --output_lengths 128 \
    --use_device_map \
    --num_gpus 2  # Distribute across 2 GPUs
```

**D. Modify Script to Use Gradient Checkpointing**
Add this to `_load_model()` method:
```python
self.model.gradient_checkpointing_enable()
```

**E. Clear Cache Between Runs**
The script already does this, but you can add more aggressive clearing:
```python
# Add to profile_inference method
import gc
gc.collect()
torch.cuda.empty_cache()
```

---

### 2. Model Access Issues (Gated Models)

**Symptoms:**
```
OSError: You are trying to access a gated repo.
```

**Solutions:**

**A. Login to Hugging Face**
```bash
huggingface-cli login
# Enter your token when prompted
```

**B. Set Token Environment Variable**
```bash
export HF_TOKEN="your_huggingface_token_here"
```

**C. Request Access**
- Visit the model page on Hugging Face
- Click "Request Access" and fill out the form
- Wait for approval (usually instant for Llama 3)

---

### 3. Slow Profiling

**Symptoms:**
- Profiling takes very long time
- Multiple configurations timing out

**Solutions:**

**A. Reduce Warmup Runs**
```bash
--warmup_runs 1  # Instead of default 3
```

**B. Profile Fewer Configurations**
```bash
# Focus on key configurations only
--batch_sizes 1 2 --input_lengths 512 --output_lengths 128
```

**C. Use Faster Data Type**
```bash
--dtype float16  # Faster than float32
# or
--dtype bfloat16  # Best on newer GPUs (A100, H100)
```

**D. Skip Existing Traces** (enabled by default)
```bash
# Re-running the same command will skip completed traces
python llm_profiler.py --model_name ... --batch_sizes 1 2 4 ...
```

---

### 4. Import Errors

**Symptoms:**
```
ModuleNotFoundError: No module named 'transformers'
```

**Solutions:**

**A. Install Requirements**
```bash
pip install -r requirements.txt
```

**B. Install Specific Packages**
```bash
pip install torch transformers accelerate
pip install sentencepiece protobuf  # For Llama models
```

**C. Use Conda Environment**
```bash
conda create -n llm_profile python=3.10
conda activate llm_profile
pip install -r requirements.txt
```

---

### 5. CUDA Version Mismatch

**Symptoms:**
```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

**Solutions:**

**A. Check CUDA Version**
```bash
nvidia-smi  # Check NVIDIA driver
nvcc --version  # Check CUDA toolkit
```

**B. Install Compatible PyTorch**
```bash
# For CUDA 11.8
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

### 6. Profile Traces Not Generating

**Symptoms:**
- Script runs but no `.json` files created
- Only metadata files present

**Solutions:**

**A. Check Permissions**
```bash
# Ensure write permissions
chmod -R 755 ./profile_traces
```

**B. Check Disk Space**
```bash
df -h  # Check available disk space
```

**C. Verify Output Directory**
```bash
# Check if directory exists and is writable
ls -la ./profile_traces
```

**D. Check for Errors in Console**
Look for Python exceptions or CUDA errors in the output.

---

### 7. Multi-GPU Issues

**Symptoms:**
```
RuntimeError: Expected all tensors to be on the same device
```

**Solutions:**

**A. Ensure Consistent Device Map**
```bash
# Use device_map properly
--use_device_map --num_gpus 2
```

**B. Check GPU Availability**
```python
import torch
print(f"Available GPUs: {torch.cuda.device_count()}")
```

**C. Modify Script for Manual Device Placement**
If `device_map="auto"` doesn't work, manually specify:
```python
# In _load_model method
device_map = {
    "model.embed_tokens": 0,
    "model.layers.0": 0,
    "model.layers.1": 0,
    # ... distribute layers across GPUs
    "model.layers.30": 1,
    "model.layers.31": 1,
    "lm_head": 1
}
self.model = AutoModelForCausalLM.from_pretrained(
    self.model_name,
    torch_dtype=self.dtype,
    device_map=device_map
)
```

---

### 8. Trace Files Too Large

**Symptoms:**
- `.json` trace files are several GBs
- Chrome tracing can't open the file

**Solutions:**

**A. Reduce Profiling Scope**
Modify the profiler schedule in `profile_inference()`:
```python
prof_schedule = schedule(
    skip_first=2,
    wait=0,
    warmup=1,
    active=1,  # Record only 1 step instead of more
    repeat=1
)
```

**B. Disable Stack Traces**
```python
with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=prof_schedule,
    on_trace_ready=lambda p: p.export_chrome_trace(f"{trace_path}.json"),
    record_shapes=False,  # Changed from True
    profile_memory=False,  # Changed from True
    with_stack=False  # Changed from True
) as prof:
```

**C. Use TensorBoard Instead**
```python
# Instead of chrome trace
on_trace_ready=torch.profiler.tensorboard_trace_handler('./log')
```

---

### 9. Inconsistent Input Lengths

**Symptoms:**
- Input tokens not matching requested length exactly
- Varies by a few tokens

**Explanation:**
This is expected due to tokenizer behavior. The script uses `max_length` padding/truncation to get as close as possible, but subword tokenization means exact token counts may vary slightly.

**Solutions:**

**A. Accept Small Variations**
The difference is usually 1-3 tokens and doesn't significantly affect profiling.

**B. Use Fixed Token IDs** (Advanced)
Modify `generate_dummy_input()`:
```python
def generate_dummy_input(self, input_length: int, batch_size: int):
    # Use fixed token IDs instead of text
    input_ids = torch.full(
        (batch_size, input_length),
        fill_value=100,  # Some valid token ID
        dtype=torch.long
    )
    attention_mask = torch.ones_like(input_ids)
    
    device = self.model.hf_device_map.get("model.embed_tokens", "cuda:0")
    inputs = {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device)
    }
    return inputs
```

---

### 10. Profiler Not Recording Data

**Symptoms:**
- Trace file created but empty or minimal data
- Chrome tracing shows no events

**Solutions:**

**A. Increase Active Steps**
```python
prof_schedule = schedule(
    skip_first=1,  # Reduced
    wait=0,
    warmup=1,
    active=3,  # Increased from 1
    repeat=1
)
```

**B. Ensure Synchronization**
```python
# After each generate call
torch.cuda.synchronize()
```

**C. Check PyTorch Version**
```bash
python -c "import torch; print(torch.__version__)"
# Ensure >= 2.0.0 for best profiler support
```

---

## Performance Optimization Tips

### 1. GPU Selection
```bash
# Profile on specific GPU
CUDA_VISIBLE_DEVICES=0 python llm_profiler.py ...

# Use multiple GPUs
CUDA_VISIBLE_DEVICES=0,1 python llm_profiler.py --use_device_map --num_gpus 2 ...
```

### 2. Reduce Logging Overhead
```python
# Add to top of llm_profiler.py
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
```

### 3. Parallel Profiling
```bash
# Profile different models in parallel
python llm_profiler.py --model_name model1 ... &
python llm_profiler.py --model_name model2 ... &
wait
```

---

## Getting Help

If you encounter issues not covered here:

1. **Check the output logs** for detailed error messages
2. **Verify your environment**:
   ```bash
   python --version  # Should be 3.8+
   nvidia-smi  # Check GPU availability
   pip list | grep torch  # Check installed packages
   ```
3. **Test with minimal configuration**:
   ```bash
   python llm_profiler.py \
       --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
       --batch_sizes 1 \
       --input_lengths 128 \
       --output_lengths 64 \
       --output_dir ./test
   ```
4. **Enable verbose error messages**:
   ```python
   # Add to script for debugging
   import traceback
   try:
       # your code
   except Exception as e:
       traceback.print_exc()
   ```

---

## Common Configuration Examples

### Memory-Constrained GPU (8GB)
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 \
    --input_lengths 128 256 512 \
    --output_lengths 64 128 \
    --dtype float16
```

### High-Memory GPU (40GB+)
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 2 4 8 16 \
    --input_lengths 128 512 1024 2048 \
    --output_lengths 128 256 512 \
    --dtype bfloat16
```

### Multi-GPU Server
```bash
python llm_profiler.py \
    --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
    --batch_sizes 1 4 8 \
    --input_lengths 512 1024 2048 \
    --output_lengths 256 512 \
    --use_device_map \
    --num_gpus 4 \
    --dtype bfloat16
```
