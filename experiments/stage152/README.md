# Stage 152 — Route the repeated width pass

Run `python repeat.py` with Stage 150 dependencies and Icarus Verilog
12 on PATH. For the first and last eight-row blocks keep Stage 139
modules and lut partitions. Compare one vs two coarse wreduce calls.
Run Stage 137's 277-vector test against RTL and against mapped Verilog
with the YoWASP iCE40 simulation library. All checks passed. Route the
mapped circuits with three Stage 59 HX8K seeds.

| First row | Once LC / median MHz | Twice LC / median MHz |
|---|---:|---:|
|0|1059 / 160.9|897 / 139.1|
|24|1071 / 155.4|921 / 139.5|

Repeating the pass saves 15.3% and 14.0% of cells but lowers estimated
frequency on both blocks. Use within-stage comparisons because splitting
the tool script can change placement inputs. Sampled functional checks
and unconstrained I/O estimates do not establish board performance.
