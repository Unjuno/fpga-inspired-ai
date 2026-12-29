# Stage 123 — Spend less of the key on unused headroom

Run `source ../stage34/env.sh && python shift.py` here. Repeat Stage 121
with 12-bit keys, depth two and the same stable tie rule. Compare fixed
right shifts with saturation to signed 12 bits after rounding. Shift
zero denotes a two-pass control choosing the smallest shift in 1–22
that rounds the vector's absolute peak to at most 2047. It requires
a maximum reduction and buffering or recomputation across all banks.

Counts are positions with any clipped score, equal eighth and ninth
scores after bank selection, and final top-five set errors, respectively.
The same 87,840 text positions are used for three heads. Fixed shift 22
reproduces Stage 121. This sweep is exploratory.

| Shift | Clipped | Tied | Errors |
|---|---:|---:|---:|
|22|0|219098|61214|
|18|0|47507|30|
|16|175381|13057|20|
|14|263520|111083|106122|
|12|263520|263520|263494|
|10|263520|263520|263517|
|Adaptive|0|20645|21|

Shift 16 nearly matches the 20-bit baseline (19 errors), despite frequent
clipping. Shifting just two bits less produces 106,122 errors. The
adaptive control avoids clipping but its extra pass is unpriced. Neither
the saturator nor adaptive shift logic is included in Stage 120 timing.
Validate any selected shift on fresh inputs before deployment.
