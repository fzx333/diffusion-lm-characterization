# Vendored from dLLM-Cache

`cache/Cache.py`, `cache/Config.py`, `cache/__init__.py`, and
`hooks/cache_hook_LLaDA.py` in this directory are copied verbatim from
[maomaocun/dLLM-cache](https://github.com/maomaocun/dLLM-cache), commit
`17235bffc8c5b587a2dc6f7dc76fcd01eab76e3a`. Licensed Apache-2.0 (see
`LICENSE`).

`hooks/__init__.py` is trimmed to export only the LLaDA hook (upstream's
version also imports Dream/LLaDA-V/MMaDA hook modules, which this profiler
doesn't use and which aren't vendored here).

They exist so `register_cache_LLaDA` / `logout_cache_LLaDA` can be applied to
the standard `trust_remote_code` LLaDA model class on the HF Hub
(`GSAI-ML/LLaDA-8B-Base`) -- the same checkpoint `profile_memory.py`'s
`LladaRunner` uses for the uncached baseline. No model code is vendored here
(unlike `fastdllm_llada_model/`): dLLM-Cache works by monkey-patching the
forward/attention/rotary-embedding methods of each transformer block
in-place at runtime, so it doesn't need a modified model class.

Not modified from upstream. Do not hand-edit; re-fetch from the source repo
if an update is needed.
