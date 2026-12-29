# Stage 183 — Fold the product generator

Run `source ../stage34/env.sh && python mac.py` with the Stage 180 tools.
Stage 180 consumed externally prepared 15-bit dot products. Here each
four-byte activation group stays on the pins for 16 centers. Stream
addresses from zero to 1536/k minus one for k parallel signed multipliers.
Read k six-bit weights per clock from block ROM. Accumulate four terms
per output and check the valid pulse and exact signed result.

| Multipliers | RAM | LC | Cycles | Median MHz | Estimated µs |
|---|---:|---:|---:|---:|---:|
|1|3|182|1538|94.46|16.28|
|2|3|310|770|86.87|8.86|
|4|3|591|386|84.76|4.55|

All 38,016 entries per design matched for seed 117 on four positions
from each Stage 124 document plus zero and both constant activation
extremes (±127). Counts include two drain cycles. HX8K timing uses
three unconstrained routes for this module alone. Address generation,
activation quantization and downstream scoring are excluded.
