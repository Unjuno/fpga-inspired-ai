# Stage 355 — Frozen tiles on unseen tuning windows

Evaluate Stage 354 choices against −1 and 0 on Stage 352 windows 408 through 567. These 160 windows were excluded from tile tuning. Compare reference, greedy and generated-trigram blocking. Rotate execution order per group after warmup. Use one paired run per group and mode. Each stream count covers 15,360 predictions per path. No IDs differ against either the same-batch serial path or the batch-one serial path.

Pooled over modes, speedups are medians of within-group ratios against −1. Rates divide 32 times stream count by median elapsed group time including prefill. There is no arrival wait in this benchmark.

Streams | Tile | Decode speedup | Rollout speedup | Median group ms | Predictions/s
--- | --- | --- | --- | --- | ---
1 | 48 | 1.020 | 1.007 | 2.372 | 13488
2 | 32 | 1.095 | 1.045 | 3.773 | 16961
4 | 96 | 1.162 | 1.093 | 6.422 | 19931
8 | 32 | 1.136 | 1.083 | 12.156 | 21059

Four streams give the largest paired improvement. Eight maximize pooled prediction rate at higher group latency. Comparing rates across batch sizes includes batched prefill and amortized dispatch effects. This is a CPU result. See Stage 357 for waiting time sensitivity.

```bash
source ../stage34/env.sh
python hold355.py
python report.py
```
