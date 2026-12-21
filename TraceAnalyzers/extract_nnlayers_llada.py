#!/usr/bin/env python3
"""
analyze_trace.py

Extracts per-layer-type time breakdowns (CPU + GPU) and per-GPU-kernel breakdowns
from a PyTorch profiler Chrome trace JSON file (as produced by torch.profiler).

Usage:
    python analyze_trace.py <trace.json> [output.json]

If output path is not specified, it defaults to <trace_basename>_nnlayer.json.
"""

import json
import re
import sys
import os
from collections import defaultdict


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# nn.Module class name → friendly layer type label.
# The suffix (_0, _1, ...) is stripped before matching.
NN_MODULE_TYPE_MAP = {
    "RMSLayerNorm":     "RMSLayerNorm",
    "Linear":           "Linear",
    "SiLU":             "SiLU",
    "RotaryEmbedding":  "RotaryEmbedding",
    "Dropout":          "Dropout",
    "Embedding":        "Embedding",
}

# Python function name fragment that identifies the attention function.
# (Not an nn.Module, so handled separately.)
ATTENTION_FN_FRAGMENT = "modeling_llada.py(662): attention"
ATTENTION_LABEL = "Attention"

# CUDA runtime/driver calls that launch GPU kernels.
# cuda_runtime: cudaLaunchKernel, cudaLaunchKernelExC  (used for elementwise, attention, etc.)
# cuda_driver:  cuLaunchKernelEx                       (used for GEMMs / cuBLAS / cuDNN)
KERNEL_LAUNCH_CALLS = {"cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def strip_template_args(name: str) -> str:
    """Collapse C++ template parameters to shorten kernel names."""
    # Replace innermost <...> repeatedly until stable
    prev = None
    while prev != name:
        prev = name
        name = re.sub(r"<[^<>]*>", "<...>", name)
    return name


def parse_layer_type(event_name: str):
    """
    Given a python_function event name, return the layer type label or None.

    Handles:
      - "nn.Module: ClassName_N"  → looks up NN_MODULE_TYPE_MAP by class name
      - names containing ATTENTION_FN_FRAGMENT → ATTENTION_LABEL
    """
    if event_name.startswith("nn.Module: "):
        class_instance = event_name[len("nn.Module: "):]  # e.g. "Linear_42"
        # Strip trailing _N index
        class_name = re.sub(r"_\d+$", "", class_instance)
        return NN_MODULE_TYPE_MAP.get(class_name)

    if ATTENTION_FN_FRAGMENT in event_name:
        return ATTENTION_LABEL

    return None


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze(trace_path: str, output_path: str):
    print(f"Loading trace: {trace_path}")
    with open(trace_path) as f:
        data = json.load(f)

    events = data["traceEvents"]
    print(f"Total events: {len(events)}")

    # ------------------------------------------------------------------
    # Step 1: Separate events by category for fast access
    # ------------------------------------------------------------------
    python_functions = []   # cat == python_function, tid == main thread
    cpu_ops = []            # cat == cpu_op
    cuda_runtime = []       # cat == cuda_runtime (kernel launch calls)
    gpu_kernels = []        # cat == kernel

    for e in events:
        cat = e.get("cat", "")
        if cat == "python_function":
            python_functions.append(e)
        elif cat == "cpu_op":
            cpu_ops.append(e)
        elif cat == "cuda_runtime":
            if e.get("name") in KERNEL_LAUNCH_CALLS:
                cuda_runtime.append(e)
        elif cat == "cuda_driver":
            if e.get("name") in KERNEL_LAUNCH_CALLS:
                cuda_runtime.append(e)
        elif cat == "kernel":
            gpu_kernels.append(e)

    print(f"  python_functions : {len(python_functions)}")
    print(f"  cpu_ops          : {len(cpu_ops)}")
    print(f"  kernel launches  : {len(cuda_runtime)} (cuda_runtime + cuda_driver)")
    print(f"  gpu kernels      : {len(gpu_kernels)}")

    # ------------------------------------------------------------------
    # Step 2: Build External id → GPU kernel duration mapping
    #
    # cuda_runtime launch event  →  has args['External id'] and args['correlation']
    # gpu kernel event           →  has args['correlation'] (same value)
    #                               and args['External id'] (also same, confirmed)
    #
    # We map External id → list of (kernel_name, duration_us)
    # ------------------------------------------------------------------

    # correlation → gpu kernel event
    corr_to_kernel = {}
    for e in gpu_kernels:
        corr = e.get("args", {}).get("correlation")
        if corr is not None:
            corr_to_kernel[corr] = e

    # External id → list of (kernel_name, dur_us)
    ext_id_to_kernels: dict[int, list] = defaultdict(list)
    for e in cuda_runtime:
        args = e.get("args", {})
        ext_id = args.get("External id")
        corr = args.get("correlation")
        if ext_id is None or corr is None:
            continue
        kernel_event = corr_to_kernel.get(corr)
        if kernel_event is None:
            continue
        kernel_name = strip_template_args(kernel_event["name"])
        kernel_dur = kernel_event.get("dur", 0.0)
        ext_id_to_kernels[ext_id].append((kernel_name, kernel_dur))

    print(f"  External ids with GPU kernels: {len(ext_id_to_kernels)}", flush=True)

    # ------------------------------------------------------------------
    # Step 3: Sort cpu_ops by ts for efficient range queries.
    #   We'll use a simple interval containment check.
    #   Since all cpu_ops are on one thread (tid=1313776), no tid filter needed.
    # ------------------------------------------------------------------
    cpu_ops_sorted = sorted(cpu_ops, key=lambda e: e["ts"])
    cpu_op_ts    = [e["ts"] for e in cpu_ops_sorted]
    cpu_op_end   = [e["ts"] + e.get("dur", 0.0) for e in cpu_ops_sorted]
    cpu_op_extid = [e.get("args", {}).get("External id") for e in cpu_ops_sorted]

    import bisect

    def get_cpu_ops_in_window(ts_start, ts_end):
        """Return list of cpu_op External ids fully contained in [ts_start, ts_end]."""
        # Find first op that starts >= ts_start
        lo = bisect.bisect_left(cpu_op_ts, ts_start)
        # Find last op that starts <= ts_end
        hi = bisect.bisect_right(cpu_op_ts, ts_end)
        result = []
        for i in range(lo, hi):
            if cpu_op_end[i] <= ts_end and cpu_op_extid[i] is not None:
                result.append((cpu_ops_sorted[i], cpu_op_extid[i]))
        return result

    # ------------------------------------------------------------------
    # Step 4: Identify layer-type python_function events and aggregate
    # ------------------------------------------------------------------

    # Infer main thread: the tid with the most python_function events
    # (background threads like tqdm monitor appear on a separate tid)
    tid_counts = defaultdict(int)
    for e in python_functions:
        tid_counts[e.get("tid")] += 1
    main_tid = max(tid_counts, key=lambda t: tid_counts[t])
    print(f"  Inferred main tid: {main_tid}")

    layer_events = []
    for e in python_functions:
        if e.get("tid") != main_tid:
            continue
        label = parse_layer_type(e["name"])
        if label is not None:
            layer_events.append((label, e))

    print(f"  Layer-type python_function events found: {len(layer_events)}", flush=True)

    # Aggregation structure per layer type:
    #   cpu_time_us, invocation_count, kernels: {name: {gpu_time_us, count}}
    agg = defaultdict(lambda: {
        "cpu_time_us": 0.0,
        "invocation_count": 0,
        "gpu_time_us": 0.0,
        "kernels": defaultdict(lambda: {"gpu_time_us": 0.0, "count": 0}),
    })

    for label, e in layer_events:
        ts_start = e["ts"]
        dur = e.get("dur", 0.0)
        ts_end = ts_start + dur

        agg[label]["cpu_time_us"] += dur
        agg[label]["invocation_count"] += 1

        # Find cpu_ops within this window and their associated GPU kernels
        contained_ops = get_cpu_ops_in_window(ts_start, ts_end)
        for cpu_op_event, ext_id in contained_ops:
            kernels = ext_id_to_kernels.get(ext_id, [])
            for kernel_name, kernel_dur in kernels:
                agg[label]["gpu_time_us"] += kernel_dur
                agg[label]["kernels"][kernel_name]["gpu_time_us"] += kernel_dur
                agg[label]["kernels"][kernel_name]["count"] += 1

    # ------------------------------------------------------------------
    # Step 5: Serialize to output JSON
    # ------------------------------------------------------------------

    # Convert defaultdicts to plain dicts and sort kernels by gpu_time desc
    output = {
        "source_file": os.path.basename(trace_path),
        "layer_types": {}
    }

    # Sort layer types by total gpu_time descending
    for label in sorted(agg.keys(), key=lambda k: -agg[k]["gpu_time_us"]):
        entry = agg[label]
        kernels_sorted = dict(
            sorted(entry["kernels"].items(), key=lambda kv: -kv[1]["gpu_time_us"])
        )
        output["layer_types"][label] = {
            "invocation_count":  entry["invocation_count"],
            "cpu_time_us":       round(entry["cpu_time_us"], 3),
            "gpu_time_us":       round(entry["gpu_time_us"], 3),
            "kernels": {
                k: {
                    "gpu_time_us": round(v["gpu_time_us"], 3),
                    "count":       v["count"],
                }
                for k, v in kernels_sorted.items()
            }
        }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nAnalysis written to: {output_path}")

    # Print a quick summary to stdout
    print("\n=== Summary ===")
    for layer, info in output["layer_types"].items():
        print(f"  {layer:20s}  invocations={info['invocation_count']:4d}  "
              f"cpu={info['cpu_time_us']/1e3:8.2f} ms  "
              f"gpu={info['gpu_time_us']/1e3:8.2f} ms  "
              f"unique_kernel_types={len(info['kernels'])}")

TRACES_DIR = "/bigtemp/fjy3ws/diffusion_models/LLaDA-8B-Instruct/traces"
OUTPUT_DIR = "/bigtemp/fjy3ws/diffusion_models/LLaDA-8B-Instruct/nnlayerbreakdown"


def process_single_trace(trace_file: str, output_dir: str) -> bool:
    """
    Process a single trace file and write analysis to output_dir.
    Returns True if processed, False if skipped or failed.
    """
    from pathlib import Path

    input_path = Path(trace_file)
    output_filename = input_path.stem + '_nnlayer.json'
    output_path = Path(output_dir) / output_filename

    # Skip if output already exists
    if output_path.exists():
        print(f"  [SKIP] Output already exists: {output_path}")
        return False

    try:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        analyze(trace_file, str(output_path))
        return True
    except Exception as e:
        print(f"  [ERROR] Failed to process {trace_file}: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    from pathlib import Path

    traces_dir = Path(TRACES_DIR)
    output_dir = Path(OUTPUT_DIR)

    if not traces_dir.is_dir():
        print(f"Error: Traces directory does not exist: {traces_dir}")
        sys.exit(1)

    trace_files = sorted(traces_dir.glob('*.json'))
    if not trace_files:
        print(f"No trace files found in: {traces_dir}")
        sys.exit(0)

    print(f"Found {len(trace_files)} trace file(s) in: {traces_dir}")
    print(f"Output directory: {output_dir}\n")

    processed = skipped = failed = 0

    for trace_file in trace_files:
        print(f"\nProcessing: {trace_file.name}", flush=True)
        result = process_single_trace(str(trace_file), str(output_dir))
        if result is True:
            processed += 1
        elif result is False:
            output_file = output_dir / (trace_file.stem + '_nnlayer.json')
            if output_file.exists():
                skipped += 1
            else:
                failed += 1

    print(f"\n{'='*60}")
    print(f"Done.")
    print(f"  Processed : {processed}")
    print(f"  Skipped   : {skipped}  (output already existed)")
    print(f"  Failed    : {failed}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()