"""
profile_sdar.py

Profiles average per-denoising-step latency of SDAR-30B-A3B-Chat under JetEngine,
broken into {compute, memory, nccl, sync/other} buckets, across a grid of
(block_length, sequence_length L) for a FIXED tensor_parallel_size (TP).

TP itself is NOT swept inside this script: JetEngine builds its process group
(via accelerate.PartialState) once per process launch, so TP=1 and TP=2 must be
two separate `accelerate launch` invocations. See run_sweep.sh.

=====================================================================
ASSUMPTIONS (confirm/edit before trusting numbers for the paper)
=====================================================================
1. block_length in {4, 32} each map to a SEPARATE checkpoint directory,
   supplied via --model_map "4=/path/to/bl4,32=/path/to/bl32".
2. Sequence length L (prompt+response) is built from SYNTHETIC random token
   ids (no chat template): prompt_len = L - block_length, response is
   EXACTLY ONE BLOCK (max_tokens = block_length). This isolates one clean
   single-block denoise trace at a controlled context length L.
3. remasking_strategy="sequential", denoising_steps=block_length -> exactly
   `block_length` DENOISE forward calls per generate(), one token committed
   per step, deterministic and comparable across block_length settings.
   Override with --denoising_steps / --remasking_strategy if you want the
   production dynamic_pmax behavior instead (step count becomes variable).
4. enforce_eager=True (CUDA graphs disabled). Graph replay collapses
   op/kernel correlation and is measured as a single opaque launch, which
   would corrupt the compute/memory/nccl split. Flip --no-enforce_eager if
   you specifically want to characterize graph-replay behavior instead
   (bucket semantics change: replayed kernels still appear individually in
   the CUDA trace, so it *should* still mostly work, but hasn't been
   validated here).
5. compute vs memory-ops is a KERNEL-NAME HEURISTIC (PyTorch Profiler has no
   native notion of this). See KERNEL_RULES below -- edit freely after
   inspecting the per-cell `kernel_breakdown_*.csv` written when
   `--dump_kernel_breakdown` is passed (lists every distinct kernel name seen,
   its assigned bucket, call count, and total device time).
6. Wall-clock and the kernel breakdown are measured in the SAME pass, on the
   SAME execution of each DENOISE step (profiler attached around a
   synchronize-bounded timer), so they're never compared across two different
   runs. Per-category device time is computed as a UNION of real kernel
   [start,end) intervals (from the exported chrome trace, restricted to actual
   GPU-track events) -- not a naive sum of per-kernel "self time" -- so
   concurrent-stream kernels (e.g. NCCL running on its own stream, overlapping
   compute on the default stream) are not double-counted. Category unions are
   then scaled down proportionally to fit exactly inside the overall GPU-busy
   union (categories can still overlap each other, e.g. comm hidden behind
   compute), so compute_ms+memory_ms+nccl_ms+sync_other_ms == wallclock_ms
   exactly. The pre-scaling raw union per category is also written
   (*_raw_ms) so you can see how much cross-category overlap got corrected.
7. The profiler is attached ONCE per cell (wrapping the whole measure_reps
   loop), not once per DENOISE step -- an earlier version re-attached it per
   step, which cost a near-constant ~45-50ms/step of pure CUPTI attach/detach
   overhead that leaked into wallclock_ms (and therefore sync_other_ms).
   Each step is still delimited by a torch.profiler.record_function() marker
   (synchronize-bounded so it fully brackets that step's device execution),
   and the resulting single trace is sliced back into per-step
   compute/memory/nccl/gpu_busy entries after the loop ends -- see
   DenoiseStepHook.end_profiling(). wallclock_ms should now be close to true
   unprofiled latency (a small residual gap from record_function's own
   bookkeeping and the two synchronize() calls per step is expected).

Run (single node, PCIe-connected H100 x2; TP=1 needs --multi_gpu even with a
single process -- accelerate's plain --num_processes=1 simple_launcher never
calls torch.distributed.init_process_group, which JetEngine's
DistributedManager requires):
  # TP=1 control
  accelerate launch --multi_gpu profile_sdar.py --tp 1 \
      --model_map "4=/models/SDAR-30B-A3B-Chat-bl4,32=/models/SDAR-30B-A3B-Chat-bl32" \
      --seq_lens 128,512,2048 --block_lengths 4,32 --dump_kernel_breakdown --out_dir ./results

  # TP=2 finding
  accelerate launch --num_processes=2 profile_sdar.py --tp 2 \
      --model_map "4=/models/SDAR-30B-A3B-Chat-bl4,32=/models/SDAR-30B-A3B-Chat-bl32" \
      --seq_lens 128,512,2048 --block_lengths 4,32 --dump_kernel_breakdown --out_dir ./results
"""
import argparse
import atexit
import bisect
import csv
import gc
import json
import os
import random
import re
import sys
import tempfile
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "JetEngine"))
from jetengine.llm import LLM
from jetengine.sampling_params import SamplingParams
from jetengine.engine.sequence import RunType


# =====================================================================
# Kernel classification heuristic (edit freely).
# Matched case-insensitively against the CUDA kernel name string reported
# by torch.profiler's key_averages(). First matching bucket wins; anything
# unmatched falls into DEFAULT_BUCKET.
# =====================================================================
KERNEL_RULES = [
    ("nccl", [r"nccl", r"all_reduce", r"all_gather", r"reduce_scatter"]),
    ("compute", [
        r"gemm", r"cutlass", r"flash", r"fmha", r"attn", r"attention",
        r"moe", r"matmul", r"sgemm", r"gemv", r"conv", r"wgrad",
        r"softmax", r"layer_norm", r"layernorm", r"rms_norm", r"rmsnorm",
        r"rotary", r"silu", r"gelu", r"activation", r"triton_",
    ]),
    ("memory", [
        r"copy", r"\bcat\b", r"concat", r"index_select", r"index_put",
        r"gather", r"scatter", r"embedding", r"cache", r"memset",
        r"\bfill\b", r"transpose", r"permute", r"paged", r"reshape",
        r"contiguous",
    ]),
]
DEFAULT_BUCKET = "compute"  # unclassified kernels (mostly small elementwise ops)


def classify_kernel(name: str) -> str:
    lname = name.lower()
    for bucket, patterns in KERNEL_RULES:
        for pat in patterns:
            if re.search(pat, lname):
                return bucket
    return DEFAULT_BUCKET


# =====================================================================
# Concurrency-aware device time extraction.
#
# torch.profiler's key_averages() reports each kernel's own "self time" on
# its own stream -- summing that across kernels is only valid if they ran
# sequentially. NCCL collectives run on their own CUDA stream and can
# genuinely overlap with compute on the default stream, so a naive sum
# double-counts that overlap (this is what produced compute_ms+nccl_ms >
# wallclock_ms for TP=2). We instead pull real [start,end) device-kernel
# intervals from the exported chrome trace and take an INTERVAL UNION
# (within a category, and overall), which cannot overcount overlap.
# =====================================================================
_warned_no_device_track = False


def _export_trace_events(prof) -> list[dict]:
    """Export a profiler's recorded trace to chrome-trace JSON and return its
    raw traceEvents list. This is the only place that touches disk / does the
    (relatively expensive) JSON parse, so callers that need multiple views of
    the same trace (device kernel intervals, record_function marker windows)
    should share one call to this instead of re-exporting per view."""
    tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    fd, path = tempfile.mkstemp(suffix=".json", dir=tmp_dir)
    os.close(fd)
    try:
        prof.export_chrome_trace(path)
        with open(path, "r") as f:
            trace = json.load(f)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return trace.get("traceEvents", [])


def _extract_device_intervals(events: list[dict]) -> list[tuple[float, float, str]]:
    """Return [(start_us, end_us, kernel_name), ...] for events that ran on an
    actual GPU stream track (not CPU launcher/aten ops)."""
    global _warned_no_device_track

    # Identify device-stream tracks from thread_name/process_name metadata
    # (robust to "cat" label differences across torch/kineto versions).
    device_tracks = set()
    for ev in events:
        if ev.get("ph") != "M":
            continue
        name = ev.get("name", "")
        args = ev.get("args", {}) or {}
        label = str(args.get("name", ""))
        if name == "thread_name" and "stream" in label.lower():
            device_tracks.add((ev.get("pid"), ev.get("tid")))
        elif name == "process_name" and ("gpu" in label.lower() or "cuda" in label.lower()):
            device_tracks.add((ev.get("pid"), "*"))

    def on_device_track(ev) -> bool:
        key = (ev.get("pid"), ev.get("tid"))
        if key in device_tracks:
            return True
        if (ev.get("pid"), "*") in device_tracks:
            return True
        return False

    intervals = [
        (float(ev["ts"]), float(ev["ts"]) + float(ev["dur"]), ev.get("name", ""))
        for ev in events
        if ev.get("ph") == "X" and ev.get("dur", 0) > 0 and on_device_track(ev)
    ]

    if not intervals:
        # Fallback: category-label heuristic (older/newer kineto builds).
        intervals = [
            (float(ev["ts"]), float(ev["ts"]) + float(ev["dur"]), ev.get("name", ""))
            for ev in events
            if ev.get("ph") == "X" and ev.get("dur", 0) > 0
            and "kernel" in str(ev.get("cat", "")).lower()
        ]
        if not intervals and not _warned_no_device_track:
            _warned_no_device_track = True
            print("[WARN] Could not identify GPU device-stream track in profiler "
                  "trace; compute/memory/nccl breakdown will be empty for this "
                  "run. Check kernel_breakdown_*.csv / trace format.", flush=True)

    return intervals


def _extract_marker_windows(events: list[dict], names: set) -> dict:
    """Return {marker_name: (start_us, end_us)} for torch.profiler.record_function
    markers matching `names`. These live in the SAME trace/clock domain as the
    device kernel intervals, so they can be used to slice one long trace back
    into per-DENOISE-step windows without any cross-clock alignment."""
    windows = {}
    for ev in events:
        if ev.get("ph") != "X":
            continue
        name = ev.get("name")
        if name in names:
            ts = float(ev["ts"])
            windows[name] = (ts, ts + float(ev.get("dur", 0)))
    return windows


def _union_duration_us(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ivs = sorted(intervals)
    total = 0.0
    cur_s, cur_e = ivs[0]
    for s, e in ivs[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def _bucketize_step(intervals: list[tuple[float, float, str]]):
    """Classify+union one DENOISE step's device-kernel intervals into
    {compute, memory, nccl} raw_ms (per-category union, so concurrent kernels
    within a category aren't double-counted), plus gpu_busy_ms (union across
    ALL categories) and overlap_ms (raw_sum - gpu_busy, i.e. how much
    cross-category concurrency, like comm hidden behind compute, there was).
    """
    cat_intervals = defaultdict(list)
    for s, e, name in intervals:
        cat_intervals[classify_kernel(name)].append((s, e))
    raw_us = {c: _union_duration_us(cat_intervals.get(c, [])) for c in _CATS}
    all_union_us = _union_duration_us([(s, e) for s, e, _ in intervals])
    raw_ms = {c: raw_us[c] / 1000.0 for c in _CATS}
    gpu_busy_ms = all_union_us / 1000.0
    raw_sum_ms = sum(raw_ms.values())
    return raw_ms, gpu_busy_ms, raw_sum_ms


# =====================================================================
# Synthetic sequence construction
# =====================================================================
def build_synthetic_prompt(vocab_size: int, prompt_len: int, mask_token_id: int,
                            special_ids: set, seed: int) -> list[int]:
    rng = random.Random(seed)
    ids = []
    while len(ids) < prompt_len:
        tok = rng.randrange(0, vocab_size)
        if tok == mask_token_id or tok in special_ids:
            continue
        ids.append(tok)
    return ids


# =====================================================================
# Per-cell profiling core
# =====================================================================
@dataclass
class CellResult:
    tp: int
    block_length: int
    seq_len: int
    batch_size: int = 1
    compute_ms: float = float("nan")
    memory_ms: float = float("nan")
    nccl_ms: float = float("nan")
    sync_other_ms: float = float("nan")
    compute_raw_ms: float = float("nan")
    memory_raw_ms: float = float("nan")
    nccl_raw_ms: float = float("nan")
    overlap_ms: float = float("nan")
    gpu_busy_ms: float = float("nan")
    wallclock_ms: float = float("nan")
    n_denoise_steps_wallclock: int = 0
    n_denoise_steps_profiled: int = 0
    oom: bool = False
    error: str = ""


_CATS = ("compute", "memory", "nccl")


class DenoiseStepHook:
    """Monkey-patches model_runner.run to isolate DENOISE-only forward calls.

    The profiler is attached ONCE per cell (begin_profiling()/end_profiling()
    wrap the whole measured loop in profile_cell), not per DENOISE step --
    re-attaching torch.profiler on every step (up to ~1300/cell for
    block_length=64) cost a near-constant ~45-50ms/step of pure CUPTI
    attach/detach overhead, which was inflating wallclock_ms and, with it,
    sync_other_ms. Each step is still individually delimited by a
    torch.profiler.record_function() marker (synchronize-bounded, so it
    fully brackets that step's actual device execution -- see install()),
    which lives in the SAME trace/clock domain as the device kernel events,
    so the one combined trace can be sliced back into per-step windows after
    the fact with no cross-clock alignment needed.

    Wall-clock and the kernel-category breakdown still come from the SAME
    execution of each DENOISE step, just recovered from one shared trace
    instead of one profiler context per step. Category times are computed as
    an interval UNION of real device-kernel [start,end) spans (see
    _extract_device_intervals), not a naive sum of per-kernel self-time, so
    kernels running concurrently on different streams (e.g. NCCL) are not
    double-counted.
    """

    def __init__(self, model_runner, collect_kernel_stats: bool = False):
        self.model_runner = model_runner
        self.original_run = model_runner.run
        self.mode = None  # None | "measure"
        self.wall_times_ms = []
        self.bucket_times_ms = {c: [] for c in _CATS}       # normalized, sum to gpu_busy_ms
        self.bucket_raw_ms = {c: [] for c in _CATS}         # pre-normalization union per category
        self.gpu_busy_ms = []                                # union across ALL categories
        self.overlap_ms = []                                 # raw_sum - gpu_busy (cross-category overlap)
        self.collect_kernel_stats = collect_kernel_stats
        self.kernel_stats = defaultdict(lambda: {"bucket": "", "count": 0, "total_ms": 0.0})
        self._installed = False
        self._prof_ctx = None
        self._step_names = []

    def install(self):
        if self._installed:
            return
        hook = self

        def patched_run(seqs, run_type, **kwargs):
            if run_type != RunType.DENOISE or hook.mode is None:
                return hook.original_run(seqs, run_type, **kwargs)

            step_name = f"denoise_step_{len(hook._step_names)}"
            torch.cuda.synchronize()
            t0 = perf_counter()
            with torch.profiler.record_function(step_name):
                result = hook.original_run(seqs, run_type, **kwargs)
                # Keep the sync INSIDE the marker: record_function's CPU-side
                # window only closes once this returns, so it ends up
                # bracketing this step's actual (async) device execution too,
                # not just the time to issue it -- that's what lets us slice
                # kernel timestamps by marker window after the fact.
                torch.cuda.synchronize()
            t1 = perf_counter()
            hook.wall_times_ms.append((t1 - t0) * 1000.0)
            hook._step_names.append(step_name)
            return result

        self.model_runner.run = patched_run
        self._installed = True

    def reset(self, mode):
        self.mode = mode
        self.wall_times_ms = []
        self.bucket_times_ms = {c: [] for c in _CATS}
        self.bucket_raw_ms = {c: [] for c in _CATS}
        self.gpu_busy_ms = []
        self.overlap_ms = []
        self.kernel_stats = defaultdict(lambda: {"bucket": "", "count": 0, "total_ms": 0.0})
        self._step_names = []

    def begin_profiling(self):
        self._step_names = []
        self._prof_ctx = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        )
        self._prof_ctx.__enter__()

    def close_profiling_if_open(self):
        """Safety net for exceptions mid-loop (e.g. OOM): end_profiling()
        never ran, so the profiler context would otherwise leak into the
        next cell. No trace processing here -- the cell already failed."""
        if self._prof_ctx is not None:
            try:
                self._prof_ctx.__exit__(None, None, None)
            except Exception:
                pass
            self._prof_ctx = None

    def end_profiling(self):
        """Close the shared profiler and slice its one combined trace back
        into per-DENOISE-step compute/memory/nccl/gpu_busy/overlap entries,
        in the same order as wall_times_ms."""
        prof = self._prof_ctx
        self._prof_ctx = None
        prof.__exit__(None, None, None)

        if not self._step_names:
            return

        events = _export_trace_events(prof)
        step_name_set = set(self._step_names)
        marker_windows = _extract_marker_windows(events, step_name_set)

        # The record_function markers used to delimit steps are themselves
        # CPU-side "X" events with (start,end) spanning ~one full step's wall
        # time by design (see install()). If the device-track heuristic in
        # _extract_device_intervals ever misclassifies their track as a GPU
        # stream, a marker would get treated as a single ~step-duration
        # "kernel" -- classify_kernel("denoise_step_N") falls through to
        # DEFAULT_BUCKET="compute", and its union with the real (microsecond-
        # scale) compute kernels collapses to ~the marker's own huge span,
        # swallowing the real breakdown and making gpu_busy_ms ~= wallclock_ms
        # look like ~0% sync/other for the wrong reason. Filter markers out
        # by name explicitly -- we know exactly what they're called.
        device_intervals = [
            iv for iv in _extract_device_intervals(events) if iv[2] not in step_name_set
        ]

        device_intervals.sort(key=lambda iv: iv[0])
        starts = [iv[0] for iv in device_intervals]

        for step_name in self._step_names:
            window = marker_windows.get(step_name)
            if window is None:
                # Missing marker (shouldn't normally happen) -- record zeros
                # defensively rather than silently misaligning the arrays.
                for c in _CATS:
                    self.bucket_raw_ms[c].append(0.0)
                    self.bucket_times_ms[c].append(0.0)
                self.gpu_busy_ms.append(0.0)
                self.overlap_ms.append(0.0)
                continue

            w_start, w_end = window
            lo = bisect.bisect_left(starts, w_start)
            hi = bisect.bisect_left(starts, w_end)
            step_intervals = device_intervals[lo:hi]

            if self.collect_kernel_stats:
                for s, e, name in step_intervals:
                    st = self.kernel_stats[name]
                    st["bucket"] = classify_kernel(name)
                    st["count"] += 1
                    st["total_ms"] += (e - s) / 1000.0

            raw_ms, gpu_busy_ms, raw_sum_ms = _bucketize_step(step_intervals)
            # raw_sum_ms >= gpu_busy_ms always (union-of-union <= sum-of-unions),
            # so this scale factor is always <= 1 -- it apportions cross-category
            # overlap (e.g. comm hidden behind compute) proportionally, rather
            # than double-counting it.
            scale = (gpu_busy_ms / raw_sum_ms) if raw_sum_ms > 0 else 0.0
            for c in _CATS:
                self.bucket_raw_ms[c].append(raw_ms[c])
                self.bucket_times_ms[c].append(raw_ms[c] * scale)
            self.gpu_busy_ms.append(gpu_busy_ms)
            self.overlap_ms.append(max(0.0, raw_sum_ms - gpu_busy_ms))


def run_generate(engine, sp, prompt_ids_batch):
    engine.generate(prompt_ids_batch, sp, use_tqdm=False)


def profile_cell(engine, hook: DenoiseStepHook, config, args, tp: int,
                  block_length: int, seq_len: int, rank: int) -> CellResult:
    result = CellResult(tp=tp, block_length=block_length, seq_len=seq_len,
                         batch_size=args.batch_size)

    vocab_size = engine.config.hf_config.vocab_size
    mask_id = engine.config.mask_token_id
    special_ids = set(engine.tokenizer.all_special_ids or [])
    prompt_len = max(1, seq_len - block_length)
    # Static batch of `batch_size` synthetic prompts, same shape (prompt_len,
    # block_length) so they prefill/denoise in lockstep (Mode 1 "ideal
    # decode" -- see JetEngine's CLAUDE.md), varied token content per item.
    prompt_ids_batch = [
        build_synthetic_prompt(
            vocab_size, prompt_len, mask_id, special_ids,
            seed=hash((block_length, seq_len, i)) & 0xFFFFFFFF,
        )
        for i in range(args.batch_size)
    ]

    sp = SamplingParams(
        temperature=1.0,
        max_tokens=block_length,
        block_length=block_length,
        denoising_steps=args.denoising_steps or block_length,
        remasking_strategy=args.remasking_strategy,
        dynamic_threshold=0.9,
        topk=0,
        topp=1.0,
    )

    try:
        # ---- warmup (outside any profiler / timing context) ----
        hook.reset(mode=None)
        for _ in range(args.warmup_reps):
            run_generate(engine, sp, prompt_ids_batch)

        # ---- single measured+profiled pass: wallclock and the kernel
        # breakdown come from the SAME execution of each DENOISE step, via
        # one profiler attached for the whole loop (see DenoiseStepHook) ----
        hook.collect_kernel_stats = args.dump_kernel_breakdown
        hook.reset(mode="measure")
        hook.begin_profiling()
        for _ in range(args.measure_reps):
            run_generate(engine, sp, prompt_ids_batch)
        hook.end_profiling()
        wall_times = hook.wall_times_ms
        n = len(wall_times)
        if n == 0:
            raise RuntimeError("No DENOISE steps captured "
                                "(check denoising_steps / block_length / scheduler).")
        result.wallclock_ms = sum(wall_times) / n
        result.n_denoise_steps_wallclock = n
        result.n_denoise_steps_profiled = n
        result.compute_ms = sum(hook.bucket_times_ms["compute"]) / n
        result.memory_ms = sum(hook.bucket_times_ms["memory"]) / n
        result.nccl_ms = sum(hook.bucket_times_ms["nccl"]) / n
        result.compute_raw_ms = sum(hook.bucket_raw_ms["compute"]) / n
        result.memory_raw_ms = sum(hook.bucket_raw_ms["memory"]) / n
        result.nccl_raw_ms = sum(hook.bucket_raw_ms["nccl"]) / n
        result.gpu_busy_ms = sum(hook.gpu_busy_ms) / n
        result.overlap_ms = sum(hook.overlap_ms) / n
        result.sync_other_ms = max(0.0, result.wallclock_ms - result.gpu_busy_ms)

        if args.dump_kernel_breakdown:
            write_kernel_breakdown(args.out_dir, tp, rank, block_length, seq_len, hook.kernel_stats)

        local_failed = 0

    except torch.cuda.OutOfMemoryError:
        result.oom = True
        result.error = "CUDA OOM"
        local_failed = 1
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            result.oom = True
            result.error = f"OOM (RuntimeError): {e}"
            local_failed = 1
        else:
            result.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            local_failed = 1
    except Exception as e:
        result.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        local_failed = 1
    finally:
        hook.close_profiling_if_open()  # in case an exception hit mid-loop
        hook.reset(mode=None)
        torch.cuda.empty_cache()
        gc.collect()

    # Cross-rank failure barrier: if TP>1 and ANY rank failed/OOM'd on this
    # cell, all ranks mark it failed and move on together, to avoid hanging
    # the NCCL group on a subsequent collective with a mismatched rank.
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        flag = torch.tensor([local_failed], device=engine.model_runner.device
                             if hasattr(engine.model_runner, "device") else "cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.SUM)
        if flag.item() > 0 and not result.oom and not result.error:
            result.error = "Skipped: peer rank failed on this cell"

    return result


def write_row(csv_path, result: CellResult, header_written: bool):
    fieldnames = ["tp", "block_length", "seq_len", "batch_size", "compute_ms", "memory_ms",
                  "nccl_ms", "sync_other_ms", "compute_raw_ms", "memory_raw_ms",
                  "nccl_raw_ms", "overlap_ms", "gpu_busy_ms", "wallclock_ms",
                  "n_denoise_steps_wallclock", "n_denoise_steps_profiled",
                  "oom", "error"]

    def fmt(x):
        return f"{x:.4f}" if x == x else ""  # NaN != NaN

    mode = "a" if header_written else "w"
    with open(csv_path, mode, newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not header_written:
            w.writeheader()
        w.writerow({
            "tp": result.tp, "block_length": result.block_length,
            "seq_len": result.seq_len, "batch_size": result.batch_size,
            "compute_ms": fmt(result.compute_ms),
            "memory_ms": fmt(result.memory_ms),
            "nccl_ms": fmt(result.nccl_ms),
            "sync_other_ms": fmt(result.sync_other_ms),
            "compute_raw_ms": fmt(result.compute_raw_ms),
            "memory_raw_ms": fmt(result.memory_raw_ms),
            "nccl_raw_ms": fmt(result.nccl_raw_ms),
            "overlap_ms": fmt(result.overlap_ms),
            "gpu_busy_ms": fmt(result.gpu_busy_ms),
            "wallclock_ms": fmt(result.wallclock_ms),
            "n_denoise_steps_wallclock": result.n_denoise_steps_wallclock,
            "n_denoise_steps_profiled": result.n_denoise_steps_profiled,
            "oom": result.oom,
            "error": result.error.replace("\n", " | ") if result.error else "",
        })


def write_kernel_breakdown(out_dir, tp, rank, block_length, seq_len, kernel_stats):
    """Per-cell dump of every distinct kernel name seen, its assigned bucket,
    call count, and total device time -- lets you verify (and retune)
    classify_kernel's regex groupings against what actually ran."""
    path = os.path.join(out_dir, f"kernel_breakdown_tp{tp}_rank{rank}.csv")
    file_exists = os.path.exists(path)
    rows = sorted(kernel_stats.items(), key=lambda kv: kv[1]["total_ms"], reverse=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["block_length", "seq_len", "kernel_name",
                                           "bucket", "count", "total_ms"])
        if not file_exists:
            w.writeheader()
        for name, st in rows:
            w.writerow({
                "block_length": block_length, "seq_len": seq_len,
                "kernel_name": name, "bucket": st["bucket"],
                "count": st["count"], "total_ms": f"{st['total_ms']:.4f}",
            })


def parse_model_map(s: str) -> dict:
    out = {}
    for part in s.split(","):
        k, v = part.split("=")
        out[int(k.strip())] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, required=True,
                     help="tensor_parallel_size for THIS process launch "
                          "(must match --num_processes passed to accelerate launch)")
    ap.add_argument("--model_map", type=str, required=True,
                     help='e.g. "4=/path/to/bl4_ckpt,32=/path/to/bl32_ckpt"')
    ap.add_argument("--block_lengths", type=str, default="4,32")
    ap.add_argument("--seq_lens", type=str, default="128,512,2048")
    ap.add_argument("--batch_size", type=int, default=1,
                     help="static batch of this many synthetic prompts per generate() "
                          "call (same block_length/seq_len shape, varied content) -- "
                          "must be <= max_num_seqs (512 default) or sequences won't "
                          "all fit in the pre-sized KV cache at once")
    ap.add_argument("--mask_token_id", type=int, default=151669)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--denoising_steps", type=int, default=0,
                     help="0 = default to block_length (one token/step, deterministic)")
    ap.add_argument("--remasking_strategy", type=str, default="sequential")
    ap.add_argument("--warmup_reps", type=int, default=5)
    ap.add_argument("--measure_reps", type=int, default=20,
                     help="repetitions of generate() per cell; each DENOISE step is "
                          "both timed and profiled in the same pass (see ASSUMPTIONS #6)")
    ap.add_argument("--enforce_eager", dest="enforce_eager", action="store_true", default=True)
    ap.add_argument("--no-enforce_eager", dest="enforce_eager", action="store_false")
    ap.add_argument("--dump_kernel_breakdown", action="store_true", default=False,
                     help="write kernel_breakdown_tp{tp}_rank{rank}.csv per cell: every "
                          "distinct kernel name seen, its assigned bucket, call count, "
                          "and total device time -- use this to verify/retune KERNEL_RULES")
    ap.add_argument("--out_dir", type=str, default="./results")
    args = ap.parse_args()

    model_map = parse_model_map(args.model_map)
    block_lengths = [int(x) for x in args.block_lengths.split(",")]
    seq_lens = [int(x) for x in args.seq_lens.split(",")]
    missing = [bl for bl in block_lengths if bl not in model_map]
    if missing:
        raise ValueError(f"--model_map missing checkpoint path(s) for block_length(s): {missing}")

    os.makedirs(args.out_dir, exist_ok=True)

    engine = None
    header_written = False
    csv_path_template = os.path.join(args.out_dir, "results_tp{tp}_rank{rank}.csv")
    rank_for_naming = None
    csv_path = None

    for block_length in block_lengths:
        model_path = model_map[block_length]

        # (Re)load engine: block_length maps to a different checkpoint dir,
        # so we can't reuse the loaded model across block_length values.
        if engine is not None:
            atexit.unregister(engine.exit)
            engine.exit()
            del hook
            del engine
            gc.collect()
            torch.cuda.empty_cache()

        engine = LLM(
            model_path,
            mask_token_id=args.mask_token_id,
            block_length=block_length,
            tensor_parallel_size=args.tp,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
        )

        rank = engine.model_runner.rank
        if csv_path is None:
            csv_path = csv_path_template.format(tp=args.tp, rank=rank)
            header_written = os.path.exists(csv_path)  # in case of resume; comment out to always overwrite
            header_written = False  # default: fresh file per invocation
            if os.path.exists(csv_path):
                os.remove(csv_path)
            if args.dump_kernel_breakdown:
                # write_kernel_breakdown() appends per cell, so start each
                # invocation from a clean file -- otherwise rows from every
                # prior job (including runs before a bugfix) silently pile up.
                kb_path = os.path.join(args.out_dir, f"kernel_breakdown_tp{args.tp}_rank{rank}.csv")
                if os.path.exists(kb_path):
                    os.remove(kb_path)

        is_main = (rank == 0)

        hook = DenoiseStepHook(engine.model_runner)
        hook.install()

        for seq_len in seq_lens:
            if is_main:
                print(f"[TP={args.tp}] block_length={block_length} L={seq_len} ...", flush=True)
            result = profile_cell(engine, hook, engine.config, args, args.tp,
                                   block_length, seq_len, rank)
            write_row(csv_path, result, header_written)
            header_written = True
            if is_main:
                if result.oom or result.error:
                    print(f"  -> FAILED: oom={result.oom} error={result.error[:200]}", flush=True)
                else:
                    print(f"  -> wallclock={result.wallclock_ms:.3f}ms "
                          f"compute={result.compute_ms:.3f}ms memory={result.memory_ms:.3f}ms "
                          f"nccl={result.nccl_ms:.3f}ms sync/other={result.sync_other_ms:.3f}ms",
                          flush=True)

    if engine is not None:
        del engine
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    print(f"[rank done] wrote {csv_path}")


if __name__ == "__main__":
    main()