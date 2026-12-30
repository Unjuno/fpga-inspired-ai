# Stage 445 — Zero operand isolation in a four-lane head

Replay Stage 441 integer head traces for seeds 116–118 on the same backbone, first 64 positions each of Stage 364 blocks 0 and 2. Each position has 24 groups of 16 codes. Four lanes share an 8-bit signed activation and receive separate 6-bit signed weights. Four beats produce four signed 15-bit sums. The trace bounds (127 and 31 in magnitude) keep partial sums in range. Python checks requantization against the native projection. Icarus checks result timing and all pre-scale sums.

Hold operands, products and partial sums on a disabled lane, clearing the accumulator on a disabled first beat. Input, weight and either-zero detection cut monitored bit transitions by 0.530%, 3.278% and 3.812% respectively from 11,364,656 dense transitions. Either-zero leaves 547,862 of 589,824 lane updates. Enable transitions rise from 48 to 66,146. There is no cycle saving.

Count changes from reset through drain on four logical copies of x, weights, products, accumulators and first enables. Synthesis may merge copies. Internal logic, glitches, clock loads and routing are outside this proxy. No power measurements.

For stages 445–449 run each script in its stage directory after sourcing `source ../stage34/env.sh`. Use the Stage 441 native build environment, NumPy 2 and Icarus (iverilog and vvp). Run `python vectors445.py`.
