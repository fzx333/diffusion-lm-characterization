# Artifact: Hardware Characterization of Diffusion vs. Autoregressive Language Model Inference

This repository contains the profiling, measurement, and plotting code behind
the IISWC 2026 paper *"Hardware Characterization of Diffusion vs.
Autoregressive Language Model Inference: Compute vs. Memory Bottlenecks."*
The paper characterizes four representative inference paradigms — an
autoregressive baseline, full-sequence masked diffusion, block diffusion, and
a larger block-diffusion+MoE model, plus a tensor-parallel study of a fifth
model, on NVIDIA H100 GPUs using NVIDIA Nsight Compute (kernel-level) and
PyTorch allocator-level (system-level) profiling.

Reproducing several figures requires H100 GPU(s) and multi-hour profiling sweeps;
see "What's included vs. what you need to (re)generate" below.

## Models under test


| Model             | Type                            | HF checkpoint (or source)                                              |
| ----------------- | ------------------------------- | ---------------------------------------------------------------------- |
| LLaMA 3-8B        | Autoregressive                  | `meta-llama/Meta-Llama-3-8B`                                           |
| LLaDA-8B          | Full-sequence masked diffusion  | `GSAI-ML/LLaDA-8B-Base`                                                |
| Dream-7B          | Full-sequence masked diffusion  | `Dream-org/Dream-v0-Base-7B`                                           |
| LLaDA2.1-mini     | Block diffusion + MoE           | `inclusionAI/LLaDA2.1-mini`                                            |
| SDAR-30B-A3B-Chat | Block diffusion (TP study only) | Separate per-block-size checkpoints; see `sdar_tp/JetEngine/README.md` |




## Hardware / software requirements

- All single-GPU experiments (Sections 4, 5, 6.1) were run on **1x NVIDIA
H100 94GB**. The tensor-parallel study (Section 6.2, `sdar_tp/`) used 4**x NVLink-connected B200** GPUs.
- CUDA 12.8, NVIDIA Nsight Compute 2025.1.1 (`ncu`) for kernel-level
profiling (`nsight_profiling/`).
- Python 3.12.12. See `environment.yml` / `requirements.txt`.
`flash-attn` is pinned to a prebuilt wheel for this specific
CUDA/torch/Python ABI; substitute a matching wheel or build from source if
your environment differs.
- `sdar_tp/JetEngine` is a vendored inference engine (MIT-licensed, from
[https://github.com/Labman42/JetEngine](https://github.com/Labman42/JetEngine)) and is **not** included in
`requirements.txt`; install it separately and editable:
  ```
  pip install -e sdar_tp/JetEngine
  ```



### Setup

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate diffusion_model
pip install -e sdar_tp/JetEngine
export HF_HOME=/path/to/your/hf/cache
```

Model checkpoints are pulled from the Hugging Face Hub on first run (set
`HF_HOME` accordingly); `SDAR-30B-A3B-Chat` requires manually downloading two
separate checkpoints (block-size-4 and block-size-64 training variants).

## What's included vs. what you need to (re)generate

This artifact ships:

- All profiling driver scripts (NCU-wrapped and PyTorch-allocator-based).
- All post-processing / aggregation scripts.
- All plotting scripts.
- The **already-aggregated CSVs** these plotting scripts consume so every figure can be
**regenerated from data without needing a GPU**.

This artifact does **not** ship:

- Raw `.ncu-rep` Nsight Compute reports or raw per-invocation "sections" CSVs
— these are the intermediate output of `ncu --import` before aggregation,
and are extremely large (individual reports range from tens of MB to
low-GB). Two scripts (`block_sweeping/aggregate_block_sweep.py`,
`memory_plots/l1_cache/build_table.py`) read this raw intermediate data;
regenerate it with `nsight_profiling/run_ncu_profile.slurm` → `run_ncu_postprocess.slurm`, or
point the `NCU_SECTIONS_DIR` env var at your own copy.
- Model weights (pulled from the Hugging Face Hub / vendor release at run
time).



## Figure/table-to-code mapping


| Paper item                                             | Code that produces it                                                      | Notes                                                                                                                                  |
| ------------------------------------------------------ | -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Fig. 1 (quality scatter, MMLU/HumanEval)               | `quality_scatter_plot/plot_quality_scatter.py`                             | Self-contained; scores hand-entered from cited sources, no GPU needed.                                                                 |
| Fig. 2 (model-level roofline vs. seq length)           | `roofline_plots/section4_1/analyze.py` + `plot_model_roofline.py`          | Reads `nsight_profiling/results/roofline_aggregated/`.                                                                                 |
| Fig. 3 (per-kernel roofline, L=1024)                   | `roofline_plots/section4_1/plot_kernel_roofline.py`                        | Same input data as Fig. 2.                                                                                                             |
| Fig. 4 (kernel latency breakdown, L=2048)              | `roofline_plots/section4_2/kernel_breakdown.py`                            |                                                                                                                                        |
| Fig. 5 (attention latency vs. seq length)              | `roofline_plots/attention_time/plot_attention_kernel_time.py`              | Reads `memory_plots/l1_cache/l1_cache_hit_rate_table.csv`.                                                                             |
| Fig. 6 (HBM memory over forward-pass index)            | `memory_plots/capacity_over_step/memory_capacity_step.py`                  | Data generated by `pytorch_memory/profile_memory.py`.                                                                                  |
| Fig. 7 (L1/L2 hit rate, HBM BW by kernel category)     | `memory_plots/cache_hit_rate/` (L2/HBM) + `memory_plots/l1_cache/` (L1)    |                                                                                                                                        |
| Fig. 8 (peak memory breakdown vs. seq length)          | `memory_plots/capacity_seq_sweep/hbm_capacity_breakdown.py`                | Data generated by `pytorch_memory/profile_memory.py`.                                                                                  |
| Fig. 9 (memory composition under diffusion KV caching) | `memory_plots/capacity_seq_sweep/hbm_capacity_breakdown_cache_variants.py` | Data from `pytorch_memory/profile_memory_fastdllm.py`, `profile_memory_dllmcache.py`, `analytical_llada2*.py`.                         |
| Fig. 10 (block size vs. throughput/BW/L2 hit rate)     | `block_sweeping/`                                                          | Data from NCU block-size sweeps + `pytorch_memory/profile_block_sweep.py`.                                                             |
| Fig. 11 (SDAR-30B TP communication scaling)            | `sdar_tp/profile_sdar.py` + `plot_breakdown.py`                            | Requires 2x H100 (PCIe) + `sdar_tp/JetEngine`.                                                                                         |
| Fig. 12 (throughput/latency vs. batch size)            | `throughput_plots/plot_throughput_latency.py`                              | Data from `pytorch_e2e/benchmark.py`.                                                                                                  |
| NCU kernel-level profiling backbone                    | `nsight_profiling/`                                                        | Drivers (`*_benchmark.py`) + `run_ncu_profile.slurm`/`run_ncu_postprocess.slurm` + `post_processing_scripts/`. Feeds Figs. 2–5, 7, 10. |




## Repository layout

```
quality_scatter_plot/   Fig. 1 — quality vs. AR scatter (self-contained)
roofline_plots/         Figs. 2, 3, 5 — roofline + attention-scaling plots
memory_plots/           Figs. 6, 7, 8, 9 — memory/cache plots
block_sweeping/         Fig. 10 — block-size sweep plots
throughput_plots/       Fig. 12 — throughput/latency plots
pytorch_memory/         Data-gen: PyTorch-allocator memory profiling harness
                        (feeds Figs. 6, 8, 9, 10); includes vendored
                        Fast-dLLM / dLLM-Cache caching code (see their
                        own README/LICENSE within)
pytorch_e2e/             Data-gen: end-to-end throughput/latency harness
                         (feeds Fig. 12)
nsight_profiling/        Data-gen + post-processing: NCU kernel-level
                         profiling backbone (feeds Figs. 2-5, 7, 10)
sdar_tp/                 Data-gen + plotting: SDAR-30B tensor-parallel
                         study (Fig. 11); includes vendored JetEngine
                         inference engine (own README/LICENSE within)
requirements.txt         pip-installable dependency list (from live env)
environment.yml          conda equivalent
LICENSE
```



## License

This repository's own code is released under the MIT License (see
`LICENSE`). Several subdirectories vendor third-party code under their
original licenses, with provenance documented in each:

- `sdar_tp/JetEngine/` — MIT (Labman42/JetEngine)
- `pytorch_memory/dllm_cache/` — Apache-2.0 (maomaocun/dLLM-cache)
- `pytorch_memory/fastdllm_llada_model/` — Apache-2.0 (NVlabs/Fast-dLLM)

