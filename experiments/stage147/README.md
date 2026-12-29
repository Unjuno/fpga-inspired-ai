# Stage 147 — Exhaust all inputs after joint mapping

Run `source ../stage34/env.sh && python check_joint.py` with NumPy and
yowasp-yosys after Stage 144. Map each multi-output plane as one iCE40
netlist. Simulate LUTs and carries for all 65,536 binary inputs with
Stage 76's combinational evaluator. Compare every output to a dot with
the original Stage 137 weights. All 9,175,040 row-pattern checks passed.
This excludes sequential state, covered separately by sampled RTL tests.

| Rows | Compact LUT4 | Lut | Share | Joint from lut | Joint from share |
|---|---:|---:|---:|---:|---:|
|4|136|117|137|115|114|
|8|254|230|252|226|218|
|16|485|450|474|449|434|

At 16 rows, joint from share saves 16 LUTs relative to independent lut
with the same carry count (58). Mapped primitive counts do not determine
routed cell use or timing.
