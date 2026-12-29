# Stage 140 — Exhaustive mapped partial sums

Run `source ../stage34/env.sh && python exhaust.py` here with NumPy and
yowasp-yosys. Map each single-row bit-plane sum separately to iCE40
logic. Simulate the mapped LUTs and carries with Stage 76's evaluator
at zero latency. Compare every 16-bit input against the original dot
with binary operands. All 32 × 3 × 65,536 = 6,291,456 checks passed.
This covers the combinational plane function. The accumulator and
serializer receive separate sampled RTL tests in Stages 137–139.

| Wiring | Table proxy | Mapped LUT4 | Carry |
|---|---:|---:|---:|
|Direct|445|1078|117|
|Compact|431|1049|117|
|Min functions|270|922|119|

The Stage 139 objective cuts mapped LUT count by 14.5% across these
isolated rows. Thirty rows improve, one ties, and one gets four LUTs
worse. Taking the fewest LUTs per row would total 905. These sums
exclude cross-row sharing and are not packed logic cell counts.
