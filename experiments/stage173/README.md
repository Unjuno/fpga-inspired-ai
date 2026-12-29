# Stage 173 — Assignment collisions and transfer

Run Stage 171 first, then `source ../stage34/env.sh && python generalize.py`.
Each head file contains 24 × 16 × 4 little-endian FP32 values followed
by 24 × 2048 four-bit IDs, low nibble first (30,720 bytes). The script
round-trips each file before evaluation. Use load(seed,warm) to read
the committed files without training.

| Stage 112 text | Accuracy | NLL | KL | Distinct assignments |
|---|---:|---:|---:|---:|
|Dense (157)|28.26%|3.371|0|–|
|Warm0|27.50%|3.380|0.0633|564–591|
|Warm4|27.69%|3.376|0.0721|655–1159|

Metrics pool 260,775 observations. In codes.csv, peak fanout counts the
most used center in any block. Tied targets count occurrences whose
assignment is shared. Unreachable counts occurrences with a smaller ID
sharing the same assignment, so a smallest-ID argmax can never select
them. This affects 646–1,079 of 86,925 targets per head. Distinct codes
can also tie. These counts do not diagnose all prediction errors.
