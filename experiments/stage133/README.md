# Stage 133 — Small parallel mean trees

Run `python tree.py` with Stage 120 tools. Register 19-bit signed inputs,
sum in 19 + log2(count) bits, then register the arithmetic right shift.
A vector presented on the first edge produces a result on the second,
with one new vector per clock. Check 133 vectors including signed extremes
and route with three HX8K seeds.

| Count | LC | Median MHz |
|---|---:|---:|
|2|60|215.5|
|4|173|148.2|
|8|406|111.8|

The two-input version matches Stage 132's 10-bit control count in the
software evaluation. It costs more cells than Stage 131's serial 16-value
reducer (49 LC, 17 cycles), fewer than its eight-lane design (438 LC,
three cycles). Excludes broadcast, score buffering and bank selection.
Frequency estimates are for separately routed circuits.
