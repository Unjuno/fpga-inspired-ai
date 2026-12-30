# Stage 394 — When overlap pays for a group boundary

Run Stage 393. Use head 116, three Stage 352 blocks, width 16, a persistent
worker, one warmup per policy and four rotations. CPU times include buffer
creation, scheduling, prefill and decode. Each cell is a median of 12
paired wall-time ratios versus bulk. First means the first input-order
group has finished decoding internally. Bulk releases all results together.
The harness returns after the entire batch. This is not time to first token.

| Profile | Serial total | Pingpong total | Dual total | Pingpong first | Dual first |
|---|---:|---:|---:|---:|---:|
| Short | 1.004 | 1.022 | 0.726 | 0.299 | 0.341 |
| Long | 0.992 | 0.781 | 0.726 | 0.306 | 0.274 |
| Stop | 1.066 | 1.085 | 0.733 | 0.337 | 0.300 |
| One | 0.996 | 1.017 | 0.839 | 0.358 | 0.323 |
| Uniform | 1.044 | 0.974 | 0.770 | 0.355 | 0.346 |
| Bypass | 1.046 | 1.062 | 0.699 | 0.343 | 0.364 |

All 288 runs matched IDs. Summing one repetition per case, boundaries
raised decode ticks from 1,517 to 1,829. Parallel ticks count aggregate
work. Pingpong prefill and decode intervals overlapped for a median 49%
of elapsed time on long and 9.4% on short. These interval intersections
include scheduling delays. Dual was faster in every profile median and
can execute two decoders in parallel. Resource budgets differ from bulk
and serial. No FPGA throughput or CPU utilization is inferred.

After Stages 395–396 run `python report.py` here for the paired summaries.
