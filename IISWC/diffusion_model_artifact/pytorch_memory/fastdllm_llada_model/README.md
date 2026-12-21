# Vendored from Fast-dLLM

`modeling_llada.py`, `configuration_llada.py`, and `__init__.py` in this
directory are copied verbatim from
[NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM), path `v1/llada/model/`,
commit `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b`. Licensed Apache-2.0 (see
license headers in each file).

They exist because the standard `trust_remote_code` LLaDA model class on the
HF Hub (`GSAI-ML/LLaDA-8B-Base`) does not support `past_key_values` /
`replace_position`, which Fast-dLLM's KV-cache generation strategies require.
`LLaDAModelLM` here is API-compatible (same architecture/weights) but adds
cache support, so it loads the same `GSAI-ML/LLaDA-8B-Base` checkpoint.

Not modified from upstream. Do not hand-edit; re-fetch from the source repo
if an update is needed.
