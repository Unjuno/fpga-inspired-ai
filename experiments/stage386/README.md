# Stage 386 — Reusing one layer of key scratch

Run `source ../stage34/env.sh` and `python scratch386.py` here. Use the
first four Stage 352 blocks, seeds 116 and 118, fixed caps 4 and 32, and
the same cap-sized pool and reserve in every variant. Scratch keeps one
ordinary contiguous 64 × 2 × 64 × 24 FP32 key tensor (768 KiB). Each block
reads this tensor for prefill, then copies its keys into the transposed
destination before reuse. Values go straight into their final location.

Trace once per case before three timed rotations. Trace metrics repeat
on the timed rows. All 144 timed outputs matched packed IDs. Scratch had
zero differing prefix, prefill and incremental words. Direct had maximum
absolute incremental error 3.22e-6. This test uses the same backbone for
both head seeds.

| Cap | Direct prefill | Scratch prefill | Direct total | Scratch total |
|---|---:|---:|---:|---:|
| 4 | 1.445 | 0.968 | 1.389 | 0.970 |
| 32 | 1.418 | 0.941 | 1.157 | 0.974 |

Cells are median paired elapsed ratios over packed across 24 pairs each.
Prefill includes conversion. Total also includes suffix allocation and
decoding through the wrapper. No peak RSS or FPGA measurements were taken.
