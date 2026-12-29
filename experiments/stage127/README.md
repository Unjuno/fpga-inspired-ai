# Stage 127 — Positive-only hardware

Run `python positive.py` here with Stage 120 dependencies. Register
the signed 34-bit product, round at the fixed shift, zero negatives
and saturate positives. Flip the unsigned MSB to reuse the signed
depth-two selector. Each configuration checks 14 pairs of tied scores
at rounding and saturation boundaries or extrema, and 32 random streams
of 128 IDs. Two drain cycles. Route each design with three HX8K seeds.

| Bits | Shift | LC | Median MHz |
|---|---:|---:|---:|
|10|17|216|103.3|
|11|16|226|103.7|
|12|15|230|108.9|
|12|14|233|105.4|
|13|14|241|102.0|
|14|13|254|101.2|
|16|11|270|101.9|

At shift 16 the unsigned 11-bit design saves eight cells versus Stage
125 signed 12-bit, with slightly lower median estimated frequency.
This small saving depends on positive score support (Stage 126).
Results cover one bank with unconstrained I/O and no board measurement.
