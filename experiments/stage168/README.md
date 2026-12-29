# Stage 168 — Rounded table engine

Run `source ../stage34/env.sh && python rounded.py` with Stage 165 tools.
Apply Stage 167 width-16 rounding after the registered multiplier on
fill. Use two 256 × 16 RAMs and a signed 21-bit accumulator. The bound
24 × 32768 fits. Same address protocol and two-cycle drain as Stage 166.
Check 2048 integer outputs on one actual position before each design's
three routes. Stage 165's external components remain excluded.

| Bits | LC | Median MHz |
|---|---:|---:|
|6|339|101.6|
|8|424|91.9|
|10|536|81.3|
|12|633|78.9|

Rounding restores the two-RAM footprint at a precision cost quantified
in Stage 167. At ten bits the median clock falls slightly vs full-width
prescaling. No measured board speedup.
