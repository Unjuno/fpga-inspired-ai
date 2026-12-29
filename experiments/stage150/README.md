# Stage 150 — Trace the module boundary effect

Run `python trace.py` with Stage 139 dependencies and YoWASP Yosys
0.72 (fef57373c). Replay the non-DSP coarse sequence from synth_ice40
and snapshot the selected top module. The first eight rows use Stage
139 and 149 generators. Arithmetic counts output bits of add, subtract
and negate. ALU and MACC count their Y bits. Registers count Q bits
of the listed word-level flip-flops. These columns cease to cover
operations after technology mapping. Final columns count primitives.

| Wiring / source | Arithmetic before → after wreduce | Registers before → after | Final LUT / carry / FF |
|---|---:|---:|---:|
|Compact modules|640 → 477|637 → 637|943 / 333 / 627|
|Compact inline|640 → 406|637 → 566|861 / 197 / 556|
|Lut modules|640 → 474|653 → 653|906 / 325 / 606|
|Lut inline|640 → 402|653 → 581|819 / 192 / 534|

The first divergence in these aggregate counts occurs at wreduce.
After arithmetic extraction the inline lut design has 184 MACC output
bits vs zero for modules. Counts alone do not explain internal pass order.
