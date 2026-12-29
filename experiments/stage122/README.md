# Stage 122 — Model-driven RTL replay

Run `source ../stage34/env.sh && python replay.py` here with Icarus
Verilog 12 on PATH. Take the first two positions of every Stage 112
text document for each trained head. Use Stage 121 score encoding and
the same Stage 116 refit layouts. Present each bank's 128 candidates
to both Stage 120 depth-two RTL designs. After one drain cycle for
parallel or two for pipeline, check both full packed keys against
integer topk. Any mismatch stops the run.

All 6,144 bank streams per width per design passed (36,864 replays).
At 12 bits, 2,432 streams per design had equal second and third scores.
None did at 20 or 24 bits. These prefix samples test RTL behavior,
not prediction accuracy. The score generator and global merge remain
software, and simulation precedes synthesis.
