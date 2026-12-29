# Stage 109 — Bank-local selection

Run `source ../stage34/env.sh && python banks.py` here. Test Stage 108
shortlists on 109,056 frozen Stage 85 positions. Stripe vocabulary IDs by
ID modulo bank count. Keep depth rows per bank by coarse score, merge to
the specified size and rerank by gathered FP32 dots. Each cell counts
positions with a different top-five set. A dash means insufficient slots.

| Bits / size | Banks | Depth 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
|4 / 12|8|–|200|7|1|1|
|4 / 12|16|19966|135|1|1|1|
|4 / 12|32|14667|63|1|1|1|
|6 / 8|8|30683|128|1|0|0|
|6 / 8|16|19621|79|0|0|0|
|6 / 8|32|14355|56|0|0|0|
|8 / 8|8|30631|117|1|0|0|
|8 / 8|16|19570|68|0|0|0|
|8 / 8|32|14304|53|0|0|0|

Even global selection missed one position at 4 bits. The Stage 108 zero
did not transfer. At six bits, 16 banks × 3 entries feed 48 scores to the
merge with no observed errors. All final errors match missing-set counts.
This simulation excludes routing, storage and cycle costs.
