# IISWC 2026 Artifact Appendix — Draft Content

Draft content for the 2-page artifact-description appendix, organized under
the section headers the IISWC 2026 AE call asks for. Copy/adapt this into
the official LaTeX appendix template (get the template from the AE page —
not included here) before submitting via HotCRP. Bracketed items are things
only you can fill in.

---

## Artifact Abstract

This artifact contains the profiling harnesses, post-processing pipelines,
and plotting scripts used to produce all measurements in "Hardware
Characterization of Diffusion vs. Autoregressive Language Model Inference:
Compute vs. Memory Bottlenecks." It covers kernel-level GPU profiling
(NVIDIA Nsight Compute) and system-level memory profiling (PyTorch
allocator instrumentation) of four representative models spanning
autoregressive, full-sequence masked diffusion, and block-diffusion+MoE
inference paradigms, plus a tensor-parallel scaling study of a fifth,
larger block-diffusion model. The artifact includes both the raw
data-collection drivers (which require H100-class GPUs to re-run) and the
already-aggregated intermediate CSVs, so every figure in the paper can be
regenerated from data without requiring GPU access.

## Meta-Information

- **Program/algorithm**: Transformer-based autoregressive and masked
  diffusion language model inference (forward-pass profiling only; no
  training).
- **Compilation**: None required beyond standard Python package
  installation; one vendored dependency (`sdar_tp/JetEngine`) is installed
  editable via `pip install -e`.
- **Binary**: N/A (pure Python + PyTorch/CUDA).
- **Data set**: Pretrained model checkpoints from the Hugging Face Hub
  (`meta-llama/Meta-Llama-3-8B`, `GSAI-ML/LLaDA-8B-Base`,
  `Dream-org/Dream-v0-Base-7B`, `inclusionAI/LLaDA2.1-mini`) and separately
  hosted `SDAR-30B-A3B-Chat` checkpoints (not redistributed in this
  artifact; each is subject to its own model license/terms).
- **Run-time environment**: Linux, CUDA 12.8, Python 3.12.12; see
  `environment.yml`/`requirements.txt` in the artifact (a direct export of
  the exact environment used for all paper experiments).
- **Hardware**: 1x NVIDIA H100 94GB GPU for all single-GPU experiments;
  2x PCIe-connected H100 94GB GPUs for the tensor-parallel study
  (Section 6.2 only). GPU-free reproduction (plotting from shipped
  aggregated CSVs) needs only a standard CPU machine.
- **Run-time state**: N/A (stateless forward-pass profiling; no shared
  external state).
- **Execution**: Batch scripts (SLURM `sbatch` on the original cluster;
  plain `python` invocations elsewhere).
- **Metrics**: GPU kernel duration, achieved TFLOPS, arithmetic intensity,
  L1/L2 cache hit rate, DRAM/HBM bandwidth utilization, HBM memory
  allocated, end-to-end throughput/latency.
- **Output**: CSV files (per-kernel and aggregated) and PDF/PNG figures
  matching Figs. 1–12 of the paper.
- **Experiments**: One experiment class per figure; see workflow below.
- **How much disk space is required**: The artifact itself is small
  (~[fill in final archive size] uncompressed). Fully regenerating raw NCU
  reports from scratch would require tens of GB of scratch space per model
  sweep (not needed to reproduce the figures — see below).
- **How much time is needed to prepare the workflow**: Approximately
  15–30 minutes (environment setup, checkpoint download).
- **How much time is needed to complete the experiments**: Regenerating all
  figures from the shipped aggregated CSVs: minutes. Regenerating the
  underlying profiling data from scratch on H100 hardware: on the order of
  [fill in — several GPU-hours across all sweeps, per your logs].
- **Publicly available**: Yes.
- **Code licenses**: MIT (this repo's own code); Apache-2.0 and MIT for
  vendored third-party components (Fast-dLLM caching code, dLLM-Cache
  caching code, JetEngine inference engine — see artifact README for
  per-directory attribution).
- **Data licenses**: Model checkpoints are third-party (see their
  respective Hugging Face model cards / release terms); not redistributed
  here.
- **Workflow framework used**: None (plain Python scripts + SLURM batch
  scripts); no containerization currently provided.
- **Archived**: [Fill in Zenodo/Figshare DOI once uploaded.]

## Artifact Access

- **Repository (development)**: [GitHub URL, if you push one — the AE call
  allows a GitHub-equivalent link during review]
- **Archived copy (for the Available badge)**: [Zenodo/Figshare DOI — must
  be uploaded before submission]

## System Requirements and Dependencies

See `README.md` in the artifact for full setup instructions. Summary:

```bash
conda env create -f environment.yml   # or: pip install -r requirements.txt
conda activate diffusion_model
pip install -e sdar_tp/JetEngine
export HF_HOME=/path/to/your/hf/cache
```

GPU experiments require an H100 94GB-class GPU (single-GPU experiments) or
two PCIe-connected H100s (tensor-parallel study only). Figure regeneration
from the shipped aggregated CSVs requires no GPU.

## Experiment Workflow

1. **(GPU-free) Regenerate all figures from shipped data**: run the
   plotting script in each of `quality_scatter_plot/`, `roofline_plots/`,
   `memory_plots/`, `block_sweeping/`, `throughput_plots/` — each reads
   already-aggregated CSVs checked into the artifact and produces a
   PDF/PNG matching the corresponding paper figure (see the
   figure-to-code mapping table in `README.md`).
2. **(GPU required) Regenerate the underlying profiling data**: run the
   NCU-wrapped driver scripts in `nsight_profiling/` (kernel-level) and the
   PyTorch-allocator harnesses in `pytorch_memory/` and `pytorch_e2e/`
   (memory/throughput), then the post-processing scripts in
   `nsight_profiling/post_processing_scripts/` to regenerate the aggregated
   CSVs consumed in step 1.
3. **(2x GPU required) Tensor-parallel study**: run
   `sdar_tp/run_tp1.slurm` and `run_tp2.slurm` (or the underlying
   `accelerate launch ... profile_sdar.py` commands directly), then
   `sdar_tp/plot_breakdown.py` to reproduce Fig. 11.

## Evaluation and Expected Results

Running each plotting script (step 1 above) should produce a PDF/PNG
visually matching the corresponding numbered figure in the paper (kernel
category proportions, roofline operating points, memory-composition
trends, etc.) up to run-to-run noise inherent to GPU kernel timing.
Absolute latency/throughput numbers regenerated from scratch on different
GPU hardware, driver/CUDA versions, or library versions than those listed
in `environment.yml` are expected to differ in magnitude while preserving
the qualitative trends the paper's claims rely on (see Table 2 in the paper
distinguishing structural vs. configuration-dependent findings).
