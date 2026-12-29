# Stage 132 — Subsample the 16-bank prefix

Run `source ../stage34/env.sh && python subset.py` here. Repeat Stage 129
with a floor mean over bank indices 0, stride, …, (count−1) × stride
in the first cycle. Pool three heads on the same 30,624 text positions.

| Count | Stride | 9-bit set errors | 10-bit set errors |
|---:|---:|---:|---:|
|2|1|6906|6|
|2|8|361|6|
|4|1|435|6|
|4|4|34|6|
|8|1|103|6|
|8|2|7325|6|
|16|1|1038|6|

Two samples suffice to match the full 10-bit error count here. At nine
bits, eight evenly spaced samples perform worse than two. The sample
indices depend on the current vocabulary placement. Validate on other
layouts before adopting a stride.
