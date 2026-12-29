# Stage 126 — Spend the sign bit on positive scores

Run `source ../stage34/env.sh && python unsigned.py` here. Repeat Stage 124,
rounding then clamping scores to unsigned keys. Pool the same three heads
over 91,872 head-position pairs. Positive clip counts positions with at
least one score above the representable range.

| Bits | Shift | Positive clip | Top-five errors |
|---|---:|---:|---:|
|10|17|0|8|
|11|16|0|6|
|12|15|0|8|
|12|14|1410|7|
|13|14|0|7|
|14|13|0|8|
|16|11|0|8|

The dense fifth and the shortlisted eighth scores were always positive.
This explains why 11 unsigned bits preserve Stage 124 fixed-16 counts
while discarding negative scores. This assumption depends on the logit
offset. A constant subtraction preserves dense rankings but could break
this selector. All errors were missing candidates before refinement.
