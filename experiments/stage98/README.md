# Stage 98 — online attention with quantized exponential updates

Use Stage 97 dependencies. Run `source ../stage34/env.sh && python -m unittest -q && python online.py`.
Stage 12 and Stage 19 explored streaming attention. This sweep tests the
Stage 96 integer exponential path in a running numerator and denominator
over all queries in the Stage 34 A model. Each tile updates the maximum,
rescales both accumulators, then adds its weighted values and weight sum.
Use the mapped exponential for new weights. For the old state compare
mapped rescaling and ordinary FP32 exp. Masked entries and empty leading
tiles contribute zero. Evaluate the same three domains as Stage 92.

| Fraction bits | Tile | Mapped forward / reverse KL | FP32 rescale forward / reverse KL |
|---|---:|---:|---:|
|6|8|2.790e-5 / 9.200e-5|1.631e-5 / 9.025e-5|
|6|32|4.130e-5 / 9.381e-5|3.247e-5 / 9.335e-5|
|10|8|1.474e-6 / 1.539e-6|6.249e-7 / 1.340e-6|
|10|32|1.449e-6 / 1.540e-6|9.580e-7 / 1.488e-6|

Worst-domain teacher KL. Single-tile baselines at width 128 are 9.382e-5
and 1.550e-6 respectively. Forward visits low positions first. Reverse
changes tile order only. At six bits, forward tiling improves on the
single-tile approximation, especially with FP32 rescaling. Tests compare
the exact-exp algorithm against float64 causal attention and check masking.
No physical timing or long-context claims.
