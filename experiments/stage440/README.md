# Stage 440 — Autoregressive amplification of approximate head errors

Run Stage 439. Feed each candidate's own winner into the next incremental
Transformer step. Start with the same dense 64-token prefix. Each causal
rollout overwrites suffix KV positions before reading them. Verify all 32
tokens, including tokens after the first disagreement. The first column
named first records a zero-based divergence position with 32 for no change.

| Mode | Frozen ID changes | Feedback ID changes | Changed sequences / 192 |
|---|---:|---:|---:|
| x1 | 30 | 111 | 24 |
| x4 | 186 | 794 | 76 |
| w1 | 139 | 1029 | 72 |

Counts use one repetition per prompt and head, totaling 6,144 predictions.
All exact paths matched. A small initial discrepancy can persist in later
positions. The two approximation families change rank between fixed-state
and feedback comparisons for x4 and w1.

Four measured rotations per window follow warmup, offset by window index.
Include the first head and 31 incremental steps. Exclude prefill, weight
packing and allocation. Median paired ratios versus base ranged from 0.996
to 1.008. No substantial CPU rollout speedup was observed.
