# Stage 579 — Share sparse updates along suffix chains

From each Stage 579–583 directory source `../stage34/env.sh`. Run `python chain579.py` with the Stage 574 g++ setup. Represent each known suffix by its one-token-shorter parent and a sorted list of local successor counts. Intern nodes with identical parent IDs and local lists. Parent depth identifies the suffix length, so merged nodes preserve the four-token match flag. A query follows at most four edges.

| Layout | Nodes | Stored updates | Array bytes |
|---|---:|---:|---:|
|Stage 574 flattened|27865|2421020|25452648|
|Parent links|27865|45605|1174083|
|Parent links and interning|20910|38574|902534|

Array sizes include the unigram prior, node metadata, gate statistics and local updates. The merged representation saves 96.45% against Stage 574. It still has 27865 Python dictionary keys. The dictionary, construction buffers, neural network and runtime buffers are excluded. Parent IDs, local counts and word IDs fit in 16 bits on this fixed split.

Mode 0 replays each interpolation in reference order. Mode 1 distributes the child scale factors over the prior and local increments, touching the full vocabulary once and adding the increments. Compare every reconstructed distribution against the Stage 569 ROM. Exact replay matches bitwise. The maximum scaled difference is 2.22e−16 with no changed count winners. Stage 582 tests near ties after mixing.
