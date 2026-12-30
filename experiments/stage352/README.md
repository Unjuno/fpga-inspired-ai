# Stage 352 — Paired holdout rollout benchmark

Freeze the Stage 350 dense fused decoder. Use the top-level README and Python files of Stages 327–346 at commit 1ee51370689af552503b3a7afcc39cfe86a7bc57. The Stage 329 tokenizer gives 573 disjoint 96-token windows. The documents share topics and templates with earlier stages.

Compare one paired run per window and feedback mode after warmup. Alternate first path by window and mode. Both use Transformer A head 116, batch one, a 64-token PyTorch prefill, 31 subsequent KV steps, and the same C++ dense integer score kernel without scan skipping. Torch uses the original PyTorch backbone, tensor feedback and shared Torch projection. Fused uses width-96 native incremental layers, scalar feedback and native projection with scoring in one call. Include prefill, decode, masking and feedback. Exclude setup, compilation, allocation of initial caches and offline weight packing.

Xeon Platinum 8573C, one Torch thread, PyTorch 2.16.0+cpu, g++ 14.2.0 with native ISA. Times are medians in ms for 32 predictions. Speedup is the median of within-window ratios.

Feedback | Torch | Fused | Paired speedup | Changed IDs
--- | --- | --- | --- | ---
Reference | 18.611 | 2.413 | 7.505× | 0
Greedy | 19.174 | 2.326 | 8.023× | 0
Generated trigram blocking | 19.565 | 2.440 | 7.798× | 0
Pooled | 19.134 | 2.391 | 7.782× | 0

Across 55,008 predictions, all winning IDs agree. Median paired speedups are 7.817× for Torch-first trials and 7.762× for fused-first trials. This comparison combines dispatch, layout, numerical implementation and projection changes. Stages 348 and 350 separate several contributions. These are shared-host CPU measurements for a small fixed network. No FPGA throughput or general model speedup is inferred.

Snapshot reconstruction requires Git history. The token archive is included.

```bash
source ../stage34/env.sh
python snapshot.py
python paired352.py
python report.py
```
