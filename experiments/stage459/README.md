# Stage 459 — Check combined activity against integrated RTL

Run `python check459.py` after Stage 458 with Icarus and vvp on PATH. Replay the full parity maps with either-zero gating for both initializations using the Stage 455 design. Refit from the saved orders on calibration only. The testbench checks every link word, decoded word, valid cycle and output sum against the unpermuted integer reference for sums. Count raw and coded registers plus 176 logical MAC bits through pipeline drain.

All 12 traces of 24,576 beats matched each of the three model counts separately. Totals were 14,648,233 from original order and 14,659,589 from joint order. The source supplies scheduled words. No source selector, physical placement, glitches or power are measured here.
