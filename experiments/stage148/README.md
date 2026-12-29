# Stage 148 — Compare primitive counts before packing

Run `python count.py` with Stage 137 dependencies. Resynthesize eight-row
designs, counting all SB_DFF variants together. Each triple gives
LUT4 / carry / flip-flop counts.

| Design | Compact | Lut |
|---|---:|---:|
|Stage 139 individual modules|943 / 333 / 627|906 / 325 / 606|
|Stage 146 central inputs|943 / 333 / 627|906 / 325 / 606|
|Stage 143 shared emitter|872 / 203 / 560|835 / 200 / 542|

Central inputs alone leave all three counts unchanged. The shared
emitter saves carry logic and registers even with no repeated tables
in these two modes. Comparing Stage 139 against Stage 143 directly
would overstate the benefit of common partial sums.
