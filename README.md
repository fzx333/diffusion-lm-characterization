# Hardware Characterization of Diffusion vs. Autoregressive Language Model Inference: working tree

This is the full working directory behind the IISWC 2026 paper *"Hardware
Characterization of Diffusion vs. Autoregressive Language Model Inference:
Compute vs. Memory Bottlenecks."* It was archived here on 2026-12-20, when the
project finished.

## Where to start

`IISWC/diffusion_model_artifact/` is the cleaned artifact prepared for artifact
evaluation. Its README lists the models, the setup steps and which script
produces each figure. Read that first.

Everything else is the original working tree the artifact was assembled from.
It also holds what the artifact leaves out: older script versions (the `old/`
subfolders), intermediate results and Slurm job logs.

## Layout

The working folders correspond to the artifact's folders by name:

| Working folder | Folder in the artifact |
| --- | --- |
| `quality_scatter_plot/` | `quality_scatter_plot/` |
| `RooflinePlots/` | `roofline_plots/` |
| `MemoryPlots/` | `memory_plots/` |
| `block_sweeping/` | `block_sweeping/` |
| `ThroughputPlots/` | `throughput_plots/` |
| `PytorchMemory/` | `pytorch_memory/` |
| `PytorchE2E/` | `pytorch_e2e/` |
| `NsightProfiling/` | `nsight_profiling/` |
| `SDAR_TP/` | `sdar_tp/` |

Folders with no counterpart in the artifact:

- `ModelProfilers/`: a PyTorch Profiler tool for Hugging Face models (has its own README).
- `TraceAnalyzers/`: scripts that extract metrics from profiler traces (has its own README).
- `old/`: early LLaDA profiling work. See `old/UPSTREAM.md`.
- `IISWC/`: the artifact, the artifact-evaluation appendix draft and the motivation figure.

## Environment

- `environment.yml` and `requirements.txt` describe the conda environment.
- `environment.frozen.txt` is the exact package list of that environment,
  captured on 2026-12-20 just before it was deleted.

## Third-party code

- `SDAR_TP/JetEngine/` is a copy of [Labman42/JetEngine](https://github.com/Labman42/JetEngine)
  (MIT) with two modified files. See `SDAR_TP/JetEngine/UPSTREAM.md`.
- `PytorchMemory/dllm_cache/` comes from maomaocun/dLLM-cache and
  `PytorchMemory/fastdllm_llada_model/` from NVlabs/Fast-dLLM (both Apache-2.0).
- `old/` was a clone of [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA) (MIT).
  The unmodified upstream files are not included.

## Not included

- Model weights (downloaded from the Hugging Face Hub at run time).
- Raw Nsight Compute reports (`.ncu-rep`).
- Python caches and build outputs.

## Before rerunning anything

Many scripts hardcode absolute paths from the cluster they ran on, both the
home directory and a scratch directory. Change them first; the scratch storage
they point to no longer exists.
