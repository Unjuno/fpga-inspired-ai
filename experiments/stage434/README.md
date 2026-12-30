# Stage 434 — Lane work versus native decode latency

Regenerate with Stage 433. Run `python report.py` here after Stage 435.
Use head 117, three Stage 364 blocks, top-eight capacity and four rotated
orders after warmup. CPU timers sum native calls, including scheduling,
histogram updates, first heads and incremental decoding. Exclude prefill,
allocation, trace capture and validation. All 864 outputs matched IDs.

Each profile below has 12 timing pairs at group size eight. Ratios are
median elapsed times relative to instrumented pad. The last column pools
the fraction of padded backbone lane steps removed by exact compaction.

| Profile | Round | Exact | Tile | Steps removed |
|---|---:|---:|---:|---:|
| Short | 0.982 | 0.967 | 0.985 | 0% |
| Long | 1.004 | 0.996 | 0.995 | 0% |
| One | 0.737 | 0.749 | 0.716 | 47.1% |
| Uniform | 0.850 | 0.782 | 0.778 | 41.8% |
| Stop ID 32 | 0.532 | 0.480 | 0.514 | 76.1% |
| Bypass | 0.367 | 0.328 | 0.304 | 86.7% |

Each lane step includes 248,832 projection MACs over three layers.
The removed fraction applies to these projection MACs. Attention length,
weight sharing and head work prevent interpreting it as a whole-model
FLOP or energy reduction. At group size 64 uniform refill removed only
6.7% of lane steps and exact time was 0.956× pad. Exact was slower for
fixed short groups of 64 (1.034×). CPU results are from a shared Xeon
Platinum 8573C.
