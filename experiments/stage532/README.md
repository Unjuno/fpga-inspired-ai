# Stage 532 — Sweep a common clock across a sampling boundary

Run `python grid532.py` then `python ../stage531/report531.py 532`. Placement 0 denotes a common hypothetical clock. All six placements for each of the three designs clear 102 MHz internally. Compare 98 through 102 MHz in 1 MHz steps. At 100 MHz with 640 ns long reads the 144 cycles-and-gap records reproduce Stages 526 and 529.

At 101 MHz a 30 ns response takes four cycles instead of three, and each positive refusal interval gains one cycle. A 640 ns response takes 65 cycles. For balanced 640 ns trials the median batch increases from 10.790 to 11.094 µs for strict, 10.585 to 10.624 for bypass and 10.685 to 10.891 for both. The effect depends on edge alignment. Stage 534 tests this sensitivity.
