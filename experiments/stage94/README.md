# Stage 94 — normalize the weight sum with a reciprocal table

Run `source ../stage34/env.sh && python reciprocal.py` as in Stage 93.
Use its ten-fractional-bit nearest weights. Find the leading one of the
positive row sum and normalize to [1,2) with 16 fractional bits. Initialize
the reciprocal from the midpoint of an equal-width bin, then perform zero,
one or two Newton updates r ← r(2 − dr), rounding products to nearest
with ties upward in Q16. Restore the exponent and multiply by the
integer weights in FP32. No final exact renormalization.

| Entries | Peak relative error 0 / 1 / 2 updates | Worst KL 0 / 1 / 2 |
|---:|---|---|
|4|.1111 / .01235 / .0001663|.001180 / 6.304e-6 / 1.544e-6|
|16|.03030 / .0009213 / .00002293|7.766e-5 / 1.562e-6 / 1.544e-6|
|64|.007751 / .00007132 / .00002289|5.725e-6 / 1.544e-6 / 1.544e-6|
|256|.001953 / .00002280 / .00002289|1.699e-6 / 1.545e-6 / 1.544e-6|

error.csv checks every integer sum from 1024 to 131072 inclusive.
With 256 entries, a second refinement slightly increases peak reciprocal
error. With 16 entries and one refinement, model KL is close to the
Stage 93 FP32 division reference of 1.544e-6. Timing, lookup ports and
refinement multiplier costs remain unmeasured.
