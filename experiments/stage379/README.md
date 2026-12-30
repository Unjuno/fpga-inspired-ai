# Stage 379 — CPU cost of physical KV indexing

Run Stage 378 to generate both tables. Use page size eight and the first
two blocks per profile at both capacities. Rotate the four layouts over
four measured repetitions after one warmup each. Report median native-call
time divided by matched dense time across 16 pairs per cell. Shared schedule,
head evaluation and allocation are timed. Prefill, prefix compaction, tensor
allocation, output checks and hidden trace capture are excluded.

| Profile | Linear | XOR | Lane rotation |
|---|---:|---:|---:|
| Equal | 1.078 | 1.080 | 1.087 |
| Spread | 1.100 | 1.077 | 1.075 |
| Stop ID 32 | 1.003 | 1.023 | 0.995 |

The CPU cost of lane rotation was higher than dense in 14/16 equal and
16/16 spread pairs. Stop ID 32 gave a mixed 7/16. No consistent CPU
advantage emerged from the lower simulated bank conflict counts. These
are repeated trials on a shared Xeon Platinum 8573C with one thread.
Run `python report.py` after Stage 380 for ratios and slower-pair counts.
