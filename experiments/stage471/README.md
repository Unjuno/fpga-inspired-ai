# Stage 471 — Exhaustive operand pairs and pipeline bubbles

Run `python verify471.py` with Icarus and Stage 470 setup. For each frozen head and each split, present all 16,384 signed byte and six-bit patterns once across the four lanes. Activate one selected lane per beat, rotating with beat index, and zero the other weights. This covers every operand pair across the bank, with one selected product per lane per four-beat sum. Insert deterministic gaps of zero to two cycles between beats. Separately replay 32 real positions from Stage 364 block 1 continuously. Use original reference sums and verify the scheduled input stream independently in Python.

All 18 RTL replays passed output valid timing and exact signed sums. Each configuration checks 16,384 lane sums with gaps and 12,288 native lane sums. The pair test does not exhaust simultaneous lane patterns or arbitrary sequences. Signed 15-bit accumulation requires bounded sums as in Stage 445.
