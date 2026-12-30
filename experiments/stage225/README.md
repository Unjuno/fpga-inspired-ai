# Stage 225 — Two-hit cap in hardware

Run `source ../stage34/env.sh && python capped.py` with Stage 221 tools.
Add a two-bit streak register to the two-tier FIFO predictor. At
start, account for whether the prior request used a hit. After two
accepted predictions force one miss, even if the table matches. Each
observed ID still updates every eligible tier. Clear the streak at
each window boundary. The cache decision still takes four clocks.

On teacher-forced inputs, the standalone RTL matches the capped
reference for all 117,230 positions. Accepted matches fall from
8,545 to 6,524 on Stage 124 and from 22,904 to 17,691 on Stage 112.
Three unconstrained HX8K routes use 822 logic cells and five RAMs,
four more cells than Stage 221. Median register frequency is 81.77 MHz.
This tests a continuously active counter, starting from the window
boundary. Stage 224 resets the streak when generation begins. A
prefill interface for that mode would need a separate streak reset.
No end-to-end or board timing was measured.
