# Stage 454 — Refit link codes after MAC scheduling

Run stages 454–457 in order from their own directories with the Stage 450 environment and `source ../stage34/env.sh`. Run `python recode454.py`. Same three heads, calibration and evaluation splits as Stage 450. Apply Stage 447 joint orders offline, then either reuse the original per-field parity maps or refit on the permuted calibration stream. No inversion flags. All mapped values decode exactly.

| Link changes | Original | Joint with original map | Joint with refit |
|---|---:|---:|---:|
| Binary |2344006|2236637|2236637|
| XOR2 |1956512|1980177|1922069|
| Full |1925345|1960029|1887880|

The order improves binary transmission but hurts both frozen codes. Refit recovers the loss. Weights repeat across positions and are known during fitting. Transfer across heads remains untested.
