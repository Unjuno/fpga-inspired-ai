# Stage 176 — On-chip indices and top-one selection

Run `source ../stage34/env.sh && python winner.py` with Stage 172 tools
and Stage 173 binaries. Pack each distinct assignment into six 16-bit
words in ROM and store a representative ID per assignment in another
ROM. After 384 ascending table writes, deassert we and stream the ROM
internally through four Stage 172 banks. Compare signed scores in
ascending representative order, keeping the earlier ID on equality.
Sample winner when done pulses. Simulation checks every unique score,
completion cycle and winning ID against all 2048 uncollapsed integer
outputs on four positions per design.

| Seed / warm | Codes | Total clocks | RAM | LC | Median MHz | Estimated µs |
|---|---:|---:|---:|---:|---:|---:|
|117 / 0|564|3774|21|968|82.8|45.6|
|117 / 4|655|4320|23|903|86.5|50.0|
|116 / 4|950|6090|31|914|86.2|70.6|

Total clocks include table fill, six reads per code and six drain clocks.
Three HX8K routes per design, unconstrained pins. This module receives
precomputed signed 15-bit table entries and only emits the best ID.
Feature extraction, table generation and probability normalization are
external. The larger 1159-code head was not routed. Its code ROM alone
would require at least 28 RAM blocks before products and representatives.
