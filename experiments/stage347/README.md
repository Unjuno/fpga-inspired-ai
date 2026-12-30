# Stage 347 — Output tiles for incremental Transformer A

Keep the 64-token PyTorch prefill and replace the next 31 single-token backbone evaluations with a C++17 kernel. The kernel carries three layers of 96-wide activations through RMS normalization, packed projections, rotary attention, gated FFNs and residual paths. Each pair of query heads reads a common KV bank. Cache layout is layer, key/value, batch one, two groups, 96 positions and 24 features.

For each matrix store contiguous tiles of B outputs per input feature. Broadcast the input to B independent accumulators before advancing. Width 1 uses row-major scalar dot products. Widths 8, 16, 32 and 96 use the same accumulation order within each output. Disable FP contraction and avoid fast math. Compilation and packing are offline.

Run every eighth Stage 329 prompt with teacher forcing and head 116. All five layouts agree exactly with each other on 496 hidden vectors each. Maximum absolute difference from batch-one PyTorch KV is 2.3842e−6. No quantized activation byte or winning ID changes in this sample. This is a fixed-shape CPU experiment. The C ABI assumes the exact packed shapes supplied by the Python wrapper.

```bash
source ../stage34/env.sh
python tiles347.py
```
