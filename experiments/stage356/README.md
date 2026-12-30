# Stage 356 — Same-tile SIMD control

Compile Stage 353 with SEPARATE_CONTROL. Negative widths −16 through −96 use the corresponding AVX-512 broadcast kernel once per stream. Positive widths share the weight loads across streams. Keep layer order, tile size, KV layout, head and batch API common. Reuse Stage 354 greedy groups. Alternate which arm runs first, four repetitions per group, 24 pairs per cell. All token IDs agree.

Median separate/shared decode time

Streams | 16 | 32 | 48 | 96
--- | --- | --- | --- | ---
1 | 0.987 | 1.000 | 1.016 | 1.023
2 | 1.860 | 1.075 | 1.093 | 1.145
4 | 1.198 | 1.101 | 1.069 | 1.089
8 | 1.276 | 1.085 | 1.116 | 1.109

The two-stream 16-wide result is unstable, with quartiles 0.596 and 2.219. Stage 358 repeats this sweep. The byte fields count logical weight operands for 31 incremental steps × 3 layers × 82,944 weights × 4 bytes, once per group or per stream. They exclude the head, normalization, prefill and activations. Hardware bandwidth was not measured.

```bash
source ../stage34/env.sh
python isolate356.py
python report.py
```
