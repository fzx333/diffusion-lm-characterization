#!/usr/bin/env python3
"""
analyze_llama_trace.py

Extracts per-layer-type time breakdowns (CPU + GPU) and per-GPU-kernel breakdowns
from a PyTorch profiler Chrome trace JSON of a Llama model, separated by prefill
and decode phases.

Layer taxonomy (all scoped to LlamaDecoderLayer iterations):
  LlamaRMSNorm    - nn.Module: LlamaRMSNorm_N
  Attention_QKV   - first 3 Linear children inside LlamaAttention (q/k/v proj)
  Attention_Core  - LlamaAttention window minus its Linear children
                    (covers RoPE application, FlashAttention, KV-cache ops)
  Attention_OProj - 4th (last) Linear child inside LlamaAttention (o_proj)
  Residual        - aten::add cpu_ops inside LlamaDecoderLayer but outside
                    all child nn.Modules (the two skip connections)
  MLP_Gate        - 1st Linear inside LlamaMLP (gate_proj)
  SiLUActivation  - nn.Module: SiLUActivation_N
  MLP_UpDown      - 2nd and 3rd Linear inside LlamaMLP (up_proj + down_proj)

Phase detection:
  - 1st LlamaForCausalLM_0 window  → prefill
  - All subsequent windows          → decode (aggregated)

Usage:
    python analyze_llama_trace.py <trace.json> [output.json]
"""

import json
import re
import sys
import os
import bisect
from collections import defaultdict


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

KERNEL_LAUNCH_CALLS = {
    "cudaLaunchKernel",    # cuda_runtime: elementwise, attention, etc.
    "cudaLaunchKernelExC", # cuda_runtime: alternate launch API
    "cuLaunchKernelEx",    # cuda_driver:  GEMMs via cuBLAS/cuDNN
}

TOP_MODULE_NAME  = "nn.Module: LlamaForCausalLM_0"
DECODER_PREFIX   = "nn.Module: LlamaDecoderLayer_"
ATTENTION_PREFIX = "nn.Module: LlamaAttention_"
MLP_PREFIX       = "nn.Module: LlamaMLP_"
RMSNORM_PREFIX   = "nn.Module: LlamaRMSNorm_"
LINEAR_PREFIX    = "nn.Module: Linear_"
SILU_PREFIX      = "nn.Module: SiLUActivation_"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def strip_template_args(name: str) -> str:
    """Collapse C++ template parameters to shorten kernel names."""
    prev = None
    while prev != name:
        prev = name
        name = re.sub(r"<[^<>]*>", "<...>", name)
    return name


def make_agg():
    return {
        "cpu_time_us": 0.0,
        "invocation_count": 0,
        "gpu_time_us": 0.0,
        "kernels": defaultdict(lambda: {"gpu_time_us": 0.0, "count": 0}),
    }


def add_kernels(agg_entry, ext_id_to_kernels, ext_ids):
    """Add GPU kernel time from a list of External ids into an aggregation entry."""
    for ext_id in ext_ids:
        for kernel_name, kernel_dur in ext_id_to_kernels.get(ext_id, []):
            agg_entry["gpu_time_us"] += kernel_dur
            agg_entry["kernels"][kernel_name]["gpu_time_us"] += kernel_dur
            agg_entry["kernels"][kernel_name]["count"] += 1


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
    # Step 1: Separate events by category
    # ------------------------------------------------------------------
    python_functions = []
    cpu_ops = []
    launch_events = []   # cuda_runtime + cuda_driver kernel launches
    gpu_kernels = []

    for e in events:
        cat = e.get("cat", "")
        name = e.get("name", "")
        if cat == "python_function":
            python_functions.append(e)
        elif cat == "cpu_op":
            cpu_ops.append(e)
        elif cat in ("cuda_runtime", "cuda_driver"):
            if name in KERNEL_LAUNCH_CALLS:
                launch_events.append(e)
        elif cat == "kernel":
            gpu_kernels.append(e)

    print(f"  python_functions : {len(python_functions)}")
    print(f"  cpu_ops          : {len(cpu_ops)}")
    print(f"  kernel launches  : {len(launch_events)} (cuda_runtime + cuda_driver)")
    print(f"  gpu kernels      : {len(gpu_kernels)}")

    # ------------------------------------------------------------------
    # Step 2: Build External id → GPU kernel list
    # ------------------------------------------------------------------
    corr_to_kernel = {}
    for e in gpu_kernels:
        corr = e.get("args", {}).get("correlation")
        if corr is not None:
            corr_to_kernel[corr] = e

    ext_id_to_kernels: dict[int, list] = defaultdict(list)
    for e in launch_events:
        args = e.get("args", {})
        ext_id = args.get("External id")
        corr   = args.get("correlation")
        if ext_id is None or corr is None:
            continue
        kernel_event = corr_to_kernel.get(corr)
        if kernel_event is None:
            continue
        kernel_name = strip_template_args(kernel_event["name"])
        kernel_dur  = kernel_event.get("dur", 0.0)
        ext_id_to_kernels[ext_id].append((kernel_name, kernel_dur))

    print(f"  External ids with GPU kernels: {len(ext_id_to_kernels)}")

    # ------------------------------------------------------------------
    # Step 3: Build sorted cpu_ops index for time-containment queries
    # ------------------------------------------------------------------
    cpu_ops_sorted = sorted(cpu_ops, key=lambda e: e["ts"])
    cpu_op_ts    = [e["ts"] for e in cpu_ops_sorted]
    cpu_op_end   = [e["ts"] + e.get("dur", 0.0) for e in cpu_ops_sorted]
    cpu_op_extid = [e.get("args", {}).get("External id") for e in cpu_ops_sorted]

    def get_ext_ids_in_window(ts_start, ts_end):
        """Return list of (cpu_op_event, ext_id) fully contained in [ts_start, ts_end]."""
        lo = bisect.bisect_left(cpu_op_ts, ts_start)
        hi = bisect.bisect_right(cpu_op_ts, ts_end)
        result = []
        for i in range(lo, hi):
            if cpu_op_end[i] <= ts_end and cpu_op_extid[i] is not None:
                result.append((cpu_ops_sorted[i], cpu_op_extid[i]))
        return result

    # ------------------------------------------------------------------
    # Step 4: Infer main thread and sort python_functions by ts
    # ------------------------------------------------------------------
    tid_counts = defaultdict(int)
    for e in python_functions:
        tid_counts[e.get("tid")] += 1
    main_tid = max(tid_counts, key=lambda t: tid_counts[t])
    print(f"  Inferred main tid: {main_tid}")

    main_py_fns = sorted(
        [e for e in python_functions if e.get("tid") == main_tid],
        key=lambda e: e["ts"]
    )
    py_fn_ts  = [e["ts"] for e in main_py_fns]
    py_fn_end = [e["ts"] + e.get("dur", 0.0) for e in main_py_fns]

    def get_py_fns_in_window(ts_start, ts_end):
        """Return python_function events fully contained in [ts_start, ts_end]."""
        lo = bisect.bisect_left(py_fn_ts, ts_start)
        hi = bisect.bisect_right(py_fn_ts, ts_end)
        result = []
        for i in range(lo, hi):
            if py_fn_end[i] <= ts_end:
                result.append(main_py_fns[i])
        return result

    # ------------------------------------------------------------------
    # Step 5: Identify prefill vs decode phase windows
    #   - 1st LlamaForCausalLM_0 invocation  → prefill
    #   - All subsequent invocations          → decode (aggregated)
    # ------------------------------------------------------------------
    top_module_events = sorted(
        [e for e in main_py_fns if e["name"] == TOP_MODULE_NAME],
        key=lambda e: e["ts"]
    )
    if len(top_module_events) < 1:
        raise ValueError(f"No '{TOP_MODULE_NAME}' events found in trace.")

    prefill_window = (top_module_events[0]["ts"],
                      top_module_events[0]["ts"] + top_module_events[0]["dur"])
    decode_windows = [
        (e["ts"], e["ts"] + e["dur"]) for e in top_module_events[1:]
    ]
    print(f"  Prefill window: {prefill_window[0]:.0f} – {prefill_window[1]:.0f} "
          f"({(prefill_window[1]-prefill_window[0])/1000:.2f} ms)")
    print(f"  Decode iterations: {len(decode_windows)}")

    def get_phase(ts):
        """Return 'prefill' or 'decode' based on event timestamp."""
        if prefill_window[0] <= ts <= prefill_window[1]:
            return "prefill"
        return "decode"

    # ------------------------------------------------------------------
    # Step 6: Process each LlamaDecoderLayer invocation
    # ------------------------------------------------------------------
    # Aggregation: phase → layer_type → {cpu_time, invocation_count, gpu_time, kernels}
    agg = {
        "prefill": defaultdict(make_agg),
        "decode":  defaultdict(make_agg),
    }

    decoder_events = sorted(
        [e for e in main_py_fns if e["name"].startswith(DECODER_PREFIX)],
        key=lambda e: e["ts"]
    )
    print(f"  LlamaDecoderLayer invocations: {len(decoder_events)}")

    for dl in decoder_events:
        phase = get_phase(dl["ts"])
        dl_ts_s = dl["ts"]
        dl_ts_e = dl["ts"] + dl["dur"]

        # Find all nn.Module children directly inside this decoder layer
        children = [
            e for e in get_py_fns_in_window(dl_ts_s, dl_ts_e)
            if e is not dl and e["name"].startswith("nn.Module:")
        ]
        child_windows = [(c["ts"], c["ts"] + c["dur"]) for c in children]

        # Helper: get ext_ids in a window, excluding sub-windows
        def ext_ids_excluding(ts_start, ts_end, exclude_windows):
            pairs = get_ext_ids_in_window(ts_start, ts_end)
            result = []
            for op, ext_id in pairs:
                op_ts_s = op["ts"]
                op_ts_e = op["ts"] + op.get("dur", 0.0)
                in_excluded = any(
                    op_ts_s >= ew[0] and op_ts_e <= ew[1]
                    for ew in exclude_windows
                )
                if not in_excluded:
                    result.append(ext_id)
            return result

        # ---- LlamaRMSNorm events ----
        rmsnorms = [c for c in children if c["name"].startswith(RMSNORM_PREFIX)]
        for e in rmsnorms:
            entry = agg[phase]["LlamaRMSNorm"]
            entry["cpu_time_us"] += e["dur"]
            entry["invocation_count"] += 1
            ids = [eid for _, eid in get_ext_ids_in_window(e["ts"], e["ts"] + e["dur"])]
            add_kernels(entry, ext_id_to_kernels, ids)

        # ---- LlamaAttention: find it and its Linear children ----
        attn_events = [c for c in children if c["name"].startswith(ATTENTION_PREFIX)]
        for attn in attn_events:
            attn_ts_s = attn["ts"]
            attn_ts_e = attn["ts"] + attn["dur"]

            # Linear children of this attention block, sorted by time
            attn_linears = sorted(
                [c for c in children
                 if c["name"].startswith(LINEAR_PREFIX)
                 and c["ts"] >= attn_ts_s and c["ts"] + c["dur"] <= attn_ts_e],
                key=lambda e: e["ts"]
            )
            attn_linear_windows = [(c["ts"], c["ts"] + c["dur"]) for c in attn_linears]

            # QKV: first 3 Linears
            for e in attn_linears[:3]:
                entry = agg[phase]["Attention_QKV"]
                entry["cpu_time_us"] += e["dur"]
                entry["invocation_count"] += 1
                ids = [eid for _, eid in get_ext_ids_in_window(e["ts"], e["ts"] + e["dur"])]
                add_kernels(entry, ext_id_to_kernels, ids)

            # O-proj: 4th Linear
            for e in attn_linears[3:4]:
                entry = agg[phase]["Attention_OProj"]
                entry["cpu_time_us"] += e["dur"]
                entry["invocation_count"] += 1
                ids = [eid for _, eid in get_ext_ids_in_window(e["ts"], e["ts"] + e["dur"])]
                add_kernels(entry, ext_id_to_kernels, ids)

            # Attention_Core: full attention window minus all Linear children
            entry = agg[phase]["Attention_Core"]
            entry["cpu_time_us"] += attn["dur"] - sum(c["dur"] for c in attn_linears)
            entry["invocation_count"] += 1
            core_ids = ext_ids_excluding(attn_ts_s, attn_ts_e, attn_linear_windows)
            add_kernels(entry, ext_id_to_kernels, core_ids)

        # ---- LlamaMLP: find it and its Linear + SiLU children ----
        mlp_events = [c for c in children if c["name"].startswith(MLP_PREFIX)]
        for mlp in mlp_events:
            mlp_ts_s = mlp["ts"]
            mlp_ts_e = mlp["ts"] + mlp["dur"]

            # Linear children of this MLP, sorted by time
            mlp_linears = sorted(
                [c for c in children
                 if c["name"].startswith(LINEAR_PREFIX)
                 and c["ts"] >= mlp_ts_s and c["ts"] + c["dur"] <= mlp_ts_e],
                key=lambda e: e["ts"]
            )

            # MLP_Gate: 1st Linear
            for e in mlp_linears[:1]:
                entry = agg[phase]["MLP_Gate"]
                entry["cpu_time_us"] += e["dur"]
                entry["invocation_count"] += 1
                ids = [eid for _, eid in get_ext_ids_in_window(e["ts"], e["ts"] + e["dur"])]
                add_kernels(entry, ext_id_to_kernels, ids)

            # MLP_UpDown: 2nd and 3rd Linears
            for e in mlp_linears[1:]:
                entry = agg[phase]["MLP_UpDown"]
                entry["cpu_time_us"] += e["dur"]
                entry["invocation_count"] += 1
                ids = [eid for _, eid in get_ext_ids_in_window(e["ts"], e["ts"] + e["dur"])]
                add_kernels(entry, ext_id_to_kernels, ids)

            # SiLUActivation
            silus = [c for c in children
                     if c["name"].startswith(SILU_PREFIX)
                     and c["ts"] >= mlp_ts_s and c["ts"] + c["dur"] <= mlp_ts_e]
            for e in silus:
                entry = agg[phase]["SiLUActivation"]
                entry["cpu_time_us"] += e["dur"]
                entry["invocation_count"] += 1
                ids = [eid for _, eid in get_ext_ids_in_window(e["ts"], e["ts"] + e["dur"])]
                add_kernels(entry, ext_id_to_kernels, ids)

        # ---- Residual: aten::add cpu_ops inside DecoderLayer but outside all child nn.Modules ----
        residual_ids = ext_ids_excluding(dl_ts_s, dl_ts_e, child_windows)
        if residual_ids:
            entry = agg[phase]["Residual"]
            # cpu_time: sum durations of the uncovered cpu_ops
            uncovered_ops = get_ext_ids_in_window(dl_ts_s, dl_ts_e)
            for op, ext_id in uncovered_ops:
                op_ts_s = op["ts"]
                op_ts_e = op["ts"] + op.get("dur", 0.0)
                in_child = any(
                    op_ts_s >= cw[0] and op_ts_e <= cw[1]
                    for cw in child_windows
                )
                if not in_child:
                    entry["cpu_time_us"] += op.get("dur", 0.0)
                    entry["invocation_count"] += 1
            add_kernels(entry, ext_id_to_kernels, residual_ids)

    # ------------------------------------------------------------------
    # Step 7: Serialize output JSON
    # ------------------------------------------------------------------
    LAYER_ORDER = [
        "LlamaRMSNorm",
        "Attention_QKV",
        "Attention_Core",
        "Attention_OProj",
        "Residual",
        "MLP_Gate",
        "SiLUActivation",
        "MLP_UpDown",
    ]

    def serialize_phase(phase_agg):
        out = {}
        for layer in LAYER_ORDER:
            if layer not in phase_agg:
                continue
            entry = phase_agg[layer]
            kernels_sorted = dict(
                sorted(entry["kernels"].items(), key=lambda kv: -kv[1]["gpu_time_us"])
            )
            out[layer] = {
                "invocation_count": entry["invocation_count"],
                "cpu_time_us":      round(entry["cpu_time_us"], 3),
                "gpu_time_us":      round(entry["gpu_time_us"], 3),
                "kernels": {
                    k: {
                        "gpu_time_us": round(v["gpu_time_us"], 3),
                        "count":       v["count"],
                    }
                    for k, v in kernels_sorted.items()
                },
            }
        return out

    output = {
        "source_file": os.path.basename(trace_path),
        "prefill": serialize_phase(agg["prefill"]),
        "decode":  serialize_phase(agg["decode"]),
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nAnalysis written to: {output_path}")

    # ------------------------------------------------------------------
    # Step 8: Print summary
    # ------------------------------------------------------------------
    for phase in ("prefill", "decode"):
        print(f"\n=== {phase.upper()} ===")
        for layer, info in output[phase].items():
            print(f"  {layer:20s}  invocations={info['invocation_count']:4d}  "
                  f"cpu={info['cpu_time_us']/1e3:7.2f} ms  "
                  f"gpu={info['gpu_time_us']/1e3:7.2f} ms  "
                  f"unique_kernel_types={len(info['kernels'])}")


TRACES_DIR = "/bigtemp/fjy3ws/diffusion_models/Llama-3-8B-Instruct/traces"
OUTPUT_DIR = "/bigtemp/fjy3ws/diffusion_models/Llama-3-8B-Instruct/nnlayerbreakdown"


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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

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

if __name__ == "__main__":
    main()