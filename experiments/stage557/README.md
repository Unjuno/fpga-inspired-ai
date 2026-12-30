# Stage 557 — Sweep all six bound pairs

Run `python splits557.py`. Combine the five new hard-input partitions with 0123 from Stage 556. The first two digits identify the positions merged to one bit. Position zero is oldest, three is most recent. The other two positions remain direct. Flat has the same unconstrained function class across permutations but its initial table follows the paired decomposition, so results can vary.

| Split | Flat 329 NLL | Bound 329 | Flat 364 NLL | Bound 364 |
|---|---:|---:|---:|---:|
|0123|2.8680|2.8479|2.7237|2.7084|
|0213|2.8755|2.9041|2.7239|2.7471|
|0312|2.8792|2.9183|2.7465|2.7866|
|1203|2.8580|2.9024|2.7218|2.7676|
|1302|2.8752|2.9279|2.7379|2.7853|
|2301|2.8723|2.9323|2.7275|2.8018|

Only merging the two oldest positions reduces mean NLL on both sets versus the matched flat model. It preserves direct access to both most recent tokens. Merging those recent positions gives the worst bound NLL on both sets. Bound loses mean top-1 accuracy in every partition. This is an exploratory sweep on the same two evaluation sets.
