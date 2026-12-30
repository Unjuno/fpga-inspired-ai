# Stage 482 — Route shifts and circular pointers with the MAC

Run `python route482.py` after Stage 481. Use three frozen heads and HX8K CT256 placements 4–6, automatic pins and 50 MHz target. Verify eight-word burst traces in RTL on each head before mapping. Nine routes per variant. Measure all logic cells and block RAMs, including storage and flow control. Repeat counts across placements refer to a single simulation per head and configuration.

| Multipliers | Depth | FIFO | Median cells | RAMs | Median MHz |
|---|---:|---|---:|---:|---:|
|2|4|Shift|665|0|128.87|
|2|4|Ring|740|0|141.50|
|1|6|Shift|597|0|115.90|
|1|6|Ring|462|3|139.84|

The original folded heads without FIFO used 512 and 364 cells respectively. Four multipliers with no queue used 823 cells and can accept each arriving word. Resource savings persist on logic cells alone, with an important qualification for the deeper ring. Yosys automatically maps that array to three RAM blocks. The shallow ring stays in logic. This is a result for these designs and tools, not a universal depth threshold.
