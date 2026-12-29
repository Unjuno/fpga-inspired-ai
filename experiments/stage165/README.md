# Stage 165 — Serial table reader and integer accumulator

Run `source ../stage34/env.sh && python engine.py` with Stage 160 tools.
Load 384 signed 15-bit products in ascending address order into two
256 × 16 RAMs. Stream 24 addresses per output, group number in the upper
five bits and center ID in the low four. Group zero resets the sum.
Scale coefficients are fixed in logic for Stage 159 head 116. Sample
each result two clocks after the final request, three with the extra
product register. Check all 2048 outputs for the first Stage 124 position
against Python integer sums before routing. Three HX8K seeds per design.

| Coefficient bits | Direct LC / median MHz | Pipelined LC / median MHz |
|---|---:|---:|
|6|325 / 53.5|326 / 77.1|
|8|419 / 54.7|419 / 75.0|
|10|542 / 52.2|540 / 69.9|
|12|635 / 49.3|638 / 66.0|

Two direct 12-bit routes and one direct 10-bit route miss 50 MHz.
The additional register clears the target for all tested seeds.
This engine needs 384 load and 49,152 read clocks plus drain per token.
It excludes table generation, assignment storage and delivery, final
rescaling and board I/O. Clock estimates are from nextpnr.
