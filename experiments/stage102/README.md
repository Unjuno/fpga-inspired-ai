# Stage 102 — fixed-point reciprocal square roots in RMSNorm

Run `source ../stage34/env.sh && python rsqrt.py` with Stage 92 dependencies.
Replace reciprocal square root in all seven normalizations of Stage 34
model A (34101). Keep FP32 mean square plus 1e-5. Factor out an even
power of two, round the remaining [1,4) argument to 16 fractional bits
and saturate at the top code. Use midpoint reciprocal square root samples.
Uniform uses equal intervals. Split assigns half the entries to [1,2)
and half to [2,4), so indexing only requires bit selection and a mux.
Use zero to two fixed-point Newton updates y ← y(3−xy²)/2 with widened
products and rounding to nearest, ties up. Restore the power of two.

| Entries | Layout | Worst KL, no update | One | Two |
|---:|---|---:|---:|---:|
|8|Uniform|.003410|1.590e-5|1.851e-9|
|8|Split|.002793|7.136e-6|4.829e-10|
|32|Uniform|.0002791|1.050e-7|2.426e-10|
|32|Split|.0001572|2.866e-8|2.360e-10|
|128|Uniform|.00001500|5.455e-10|2.476e-10|
|128|Split|.00001049|3.472e-10|2.419e-10|

Worst across the same three domains as Stage 92. errors.csv checks all
196608 normalized inputs per configuration. At 32 entries one update
reduces maximum relative error to .000351 for split versus .000771
for uniform. After two updates max error is slightly higher for split.
One model, CPU arithmetic simulation. No multiplier or timing estimate.
