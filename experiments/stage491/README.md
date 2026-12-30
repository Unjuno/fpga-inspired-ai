# Stage 491 — Locate the bottleneck after connecting the dispatcher

Run `python joined491.py` and `python report491.py` after Stage 489. Route the combined controller, tag storage and head 116 on placement seeds 1–3. Keep the operand address and data ports external. The unused coded bus can be optimized internally. These frequencies omit the external address-to-data path and board constraints.

| R | Service | Cells | Median internal MHz |
|---|---|---:|---:|
|4|Round robin|636|90.67|
|0|Round robin|634|97.21|
|1|Round robin|666|87.94|
|1|Longest|683|73.11|
|1|Capped|659|78.00|
|1|Oldest|635|93.64|

All 18 reported internal critical paths start at a queue occupancy counter. The round-robin reservation that protected the light flow in Stage 487 costs 32 cells over fully shared round robin here. Equal service-cycle counts can still give different internal timing limits. The next experiment can use the 16-cycle job interval to precompute dispatch decisions.
