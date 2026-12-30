# Stage 534 — Perturb word deadlines near the clock boundary

Run `python spread534.py`, `python pairs534.py` and `python ../stage531/report531.py 534`. Use independent integer offsets uniformly drawn from −4 through +4 ns for each response and each positive refusal interval. Preserve zero waits and pair the offsets across clocks and controllers. Each step compares 576 matched batches across three designs, four long delays, three skew patterns and sixteen seeds.

| MHz step | Fixed slower count | Perturbed slower count | Fixed median change ns | Perturbed median change ns |
|---|---:|---:|---:|---:|
|98 → 99|24|21|−79.21|−83.80|
|99 → 100|2|10|−105.76|−87.78|
|100 → 101|412|108|+133.17|−61.83|
|101 → 102|8|12|−76.83|−78.87|

At 100 → 101 MHz the median change reverses sign. Aligning all short delays to exact multiples of 10 ns exaggerates the penalty. This one noise distribution leaves some exact boundaries and does not estimate the behavior of a specific memory device.
