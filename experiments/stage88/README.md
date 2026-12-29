# Stage 88 — prune a binary interval tree for SiLU

Run `source ../stage34/env.sh && python dyadic.py` in Stage 86's environment.
Cover magnitudes [0,16] rather than cutting off at 8. Interpolate integer
endpoints with the Stage 86 rounding rule. Each binary node can keep one
line or split in half. Dynamic programming minimizes summed squared error
over exactly n leaves by trying all feasible left/right budget allocations.
Store all knot indices in knots.csv. Equal uses regular intervals. Uniform
weights each magnitude code equally. Train weights by observed counts from
the first two Stage 34 A training batches (1327104 gates). Ties follow
iteration order. The endpoint at 16 is fixed in every design.

| Intervals | Equal max error | Uniform max error | Train max error |
|---|---:|---:|---:|
|8|.15319|.015193|.023783|
|16|.054401|.003911|.023783|
|32|.015193|.001034|.002574|
|64|.003911|.000352|.002574|

Uniform optimization reduces maximum error by 14.7 times at 32 intervals.
Training weights sacrifice unobserved inputs. The objective covers squared
error, so the maximum need not decrease at every split. Use Stage 90 for
the higher precision network evaluation. No decoder cost in this stage.
