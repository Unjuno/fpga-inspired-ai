# Stage 455 — Route the coded link into the integer head

Run `python dot455.py` using Stage 446 tools after Stage 454. Register a raw 32-bit word then a visible encoded word, decode directly into Stage 445 and delay valid and group controls. For each of ten designs Icarus checks every encoded and decoded word, transition count, result timing and all pre-scale sums on 24,576 beats of head 116 block 0. All passed. Three HX8K placements per design with Stage 446 assumptions. Seed in raw.csv is the placement seed.

| Order | Code | Dense cells / median MHz | Either-zero cells / median MHz |
|---|---|---:|---:|
| Original | Binary |691 / 103.75|797 / 105.51|
| Original | XOR2 |700 / 106.13|unmeasured|
| Original | Full |710 / 106.21|unmeasured|
| Joint | Binary |691 / 103.75|797 / 105.51|
| Joint | Refit XOR2 |699 / 104.43|809 / 106.13|
| Joint | Refit full |705 / 105.51|822 / 105.78|

Full refit adds 25 cells over the gated binary head. The isolated link timing differences in Stage 451 largely disappear here. These internal estimates have no board constraints. The source supplies scheduled words, excluding Stage 449 selector cost. Binary schedules therefore have identical hardware. Repeated transition counts across placements come from one RTL replay per design.
