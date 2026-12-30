# Stage 566 — Map calibrated selectors to iCE40 LUTs

Run `python map566.py` using yowasp-yosys and the Stage 502 Icarus setup. Encode each 16-entry table as a four-bit address and five-bit unsigned numerator over 16. Deduplicate identical tables across the 90 configurations from Stages 563 and 564. Synthesize the 56 distinct functions individually with synth_ice40, then simulate all 16 addresses per mapped function against the learned entries. All 896 comparisons passed, including addresses unused in calibration.

The count selector uses 1, 2, 3 and 4 SB_LUT4 cells at levels 0–3 respectively. At level 4 it uses four for five seeds and five for one. The level 0 context selector reduces to a constant for seeds 202 and 206. These are isolated combinational selectors. Feature extraction, dictionary access, expert evaluation, probability mixing, routing and clock timing are excluded.
