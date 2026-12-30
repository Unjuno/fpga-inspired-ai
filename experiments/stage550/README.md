# Stage 550 — Verify mapped recovery under backpressure

Run `python gate550.py` with Stage 502 primitive models. Select the most exception-heavy Stage 549 trace for each design. All four mapped designs passed with two RAMs each. The model predicts 8, 4, 6 and 3 carried offers above the tightened limit for wide 16, wide 64, tight 16 and tight 64 respectively. Zero-delay simulation checks external request and result traces. Internal mode is checked in Stage 549.
