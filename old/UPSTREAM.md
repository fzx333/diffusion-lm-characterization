# Where this folder came from

This folder was a working clone of [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA)
(MIT, see `LICENSE`) at commit `570f29032d6824ea14977c89a8eb402e6eb25f96`.

No upstream file was modified, so the upstream files are not stored here. This
folder holds only what was added on top of that checkout: profiling scripts,
batch scripts, plots, tables and job logs.

To rebuild the original folder:

```bash
git clone https://github.com/ML-GSAI/LLaDA.git llada && cd llada
git checkout 570f29032d6824ea14977c89a8eb402e6eb25f96
cp -rn <this folder>/. .
```
