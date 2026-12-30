# Stage 476 — Account for early-enable switching

Run `python activity476.py` with Stage 473 setup and `python report476.py` to pool counts and compute paired timing ratios. Replay 32 positions of Stage 364 block 1 per head continuously, 12,288 beats per design and head. Check output timing and exact sums. Count changes from reset through drain on raw and encoded registers, four logical operand copies, split partial products, product registers, accumulators, first enables and the extra decoded word or mask where present.

| Mode | Raw and link | MAC | Extra | Total |
|---|---:|---:|---:|---:|
| Split3 |1023205|4008099|0|5031304|
| Dense |1023205|4163565|0|5186770|
| Bus |1023205|4008099|0|5031304|
| Decoded |1023205|4008099|553446|5584750|
| Ahead |1023205|4008099|15658|5046962|
| Late |1023205|4071017|15658|5109880|

Ahead adds 15,658 changes over bus and removes 537,788 versus decoded. Late increases logical operand activity but uses fewer registered cells. Logical copies may merge, particularly with dense or late capture. This measure excludes other pipeline controls, combinational logic, glitches, capacitance, routing and clocks. No power measurements.
