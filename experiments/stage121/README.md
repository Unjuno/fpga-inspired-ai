# Stage 121 — Integer keys for the bank selector

Run `source ../stage34/env.sh && python keys.py` here. Use Stage 117's
three trained heads, eight-bit signed symmetric operands and refit banks.
Scale each weight row's integer dot by its relative maximum quantized to
0–4095. Drop the shared positive activation factor. The product magnitude
is bounded by 96 × 127² × 4095, fitting signed 34 bits. Round half toward
positive infinity after shifting right by 34 minus the key width.

Use Stage 120's smaller-ID tie rule for local selection and global merge.
Gather eight candidates for FP32 refinement. Resolve FP32 ties by smaller
ID for both dense reference and refinement, changing the Stage 117 tie
convention. Tied counts positions with equal integer scores at ranks
eight and nine after bank selection. Repeated texts across heads give
263,520 head-position pairs per configuration.

| Bits | Depth | Missing | Final errors | Tied |
|---|---:|---:|---:|---:|
|12|1|57920|57920|214420|
|12|2|61214|61214|219098|
|20|1|74|74|2872|
|20|2|19|19|3253|
|24|1|72|72|211|
|24|2|17|17|233|

All final errors lacked a required candidate. At 12 bits, retaining a
second row per bank increased errors. The extra candidates compete for
the same eight slots under severe rounding. Moving from 20 to 24 bits
recovers only two more positions at depth two in aggregate.

Run `python -m unittest -q` here to check rounding boundaries, signed key order, ID decoding and deterministic ties.
