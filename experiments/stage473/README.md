# Stage 473 — Move zero detection ahead of parity decoding

Use Stage 472 tools. In each directory source `../stage34/env.sh`. Run `python early473.py`. Each frozen code is a field-local permutation mapping zero to zero. Verify this over the entire field domain. Therefore a field-wide OR gives the same result before or after encoding. Compare three ways to remove the registered decoder from Stage 472 while keeping the exposed 32-bit encoded bus and partitioned multiplier.

* Dense disables zero gating.
* Bus evaluates field ORs on the encoded bus in parallel with decoding.
* Ahead tests raw input fields in parallel with encoding. Register four lane enables beside the coded bus. This requires four internal sideband signals between endpoints. A standalone receiver with only 32 bus wires could use the bus variant.

All three have five cycles from last input capture to result. Check native Stage 364 block 1 sums and valid timing over 32 positions per head with deterministic bubbles before routing. Use the same HX8K placement seeds 4–6 as Stage 472. Automatic pins and internal frequency estimates only.

| Mode | Median cells | Median MHz | Faster than registered decode |
|---|---:|---:|---:|
| Stage 472 registered decode |791|143.493|baseline|
| Dense |642|148.655|6/9|
| Bus |759|140.390|5/9|
| Ahead |763|159.974|9/9|

Ahead has a median paired frequency ratio of 1.0914. It moves control work into the preceding stage. Stage 475 checks additional placement seeds and Stage 476 counts the sideband transitions.
