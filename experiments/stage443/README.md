# Stage 443 — Native certification with exact fallback

Run `source ../stage34/env.sh` then `python guard443.py` here. Use
Stage 442 inputs and thresholds. Precompute the sixteen-weight extrema
per input. Track the two highest approximate integer keys. The winner
variant recomputes one four-term projection for each affected group at
the provisional winner. When the certificate fails, recompute the full
projection and scan. If no nonzero inputs were omitted, score directly.

| Mode | Accepted / 6144 | Median elapsed / base |
|---|---:|---:|
| x1 range | 5839 | 1.092 |
| x1 winner | 6005 | 1.051 |
| x4 range | 3990 | 1.393 |
| x4 winner | 4879 | 1.197 |

All native counts matched Python. All final IDs matched exact scoring.
Each ratio pairs 60 calls across 12 groups of 512 positions and five
rotations after warmup. Timings include quantization, projection, bounds,
ranking and fallback. Even with 97.7% acceptance for x1 winner, the
extra work outweighed the saved arithmetic on this CPU.
