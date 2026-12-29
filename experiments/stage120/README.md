# Stage 120 — Streaming bank selector on iCE40 HX8K

Run `python selector.py` here with Icarus Verilog 12, NumPy, yowasp-yosys
and yowasp-nextpnr-ice40 on PATH. Compare parallel insertion (pipeline 0)
with registered compare-exchange stages (1). Each bank accepts one valid
score and 11-bit global ID per cycle. Flip the signed score's sign bit,
append inverted ID, and use a leading valid bit to form an unsigned key.
Larger wins, then smaller ID. Reset before each independent stream.
After the last valid input, drain one cycle for parallel insertion or
depth cycles for the chain. Only the final result is consumed.

Each configuration checks 32 streams of 128 distinct IDs in RTL against
Python sorting, including constant scores, signed extremes, sorted streams
and valid gaps. Then synthesize and route the registered bank for three
seeds using Stage 59 (CT256, 50 MHz target, unconstrained pins). MHz
is nextpnr's register timing estimate. No board measurement, full-bank
array, inter-bank merge, score generation or external timing is included.

| Score bits | Depth | Parallel LC / median MHz | Chain LC / median MHz |
|---|---:|---:|---:|
|12|1|92 / 114.3|–|
|12|2|159 / 106.7|184 / 107.4|
|12|3|226 / 100.6|274 / 100.7|
|20|1|124 / 99.5|–|
|20|2|214 / 94.6|246 / 91.8|
|20|3|308 / 93.0|372 / 89.8|
|24|1|135 / 95.4|–|
|24|2|236 / 87.9|270 / 83.6|
|24|3|335 / 86.6|407 / 85.8|

All 45 routes exceeded the target. The chain always consumed more cells
and showed no consistent median frequency advantage at these depths.
