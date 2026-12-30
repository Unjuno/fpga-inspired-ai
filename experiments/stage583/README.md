# Stage 583 — Price the near-tie replay guard

Run `python replay583.py` and `python report583.py 580 581 583`. Repeat Stage 581 with guarded replay replacing scaled reconstruction. The extra check scans the fused scratch scores for any other ID within 1e−12 of the maximum. The exact path uses the same neural probabilities and original interpolation order. The guard does not correct upstream neural rounding.

| Policy | Archive | Flat / exact | Flat / guarded | Flat / fused |
|---|---|---:|---:|---:|
|Five weights|329|0.772|0.925|1.015|
|Five weights|364|0.796|0.943|1.024|
|8/16|329|0.860|0.967|1.057|
|8/16|364|0.874|0.991|1.059|
|14/16|329|0.818|0.942|1.040|
|14/16|364|0.791|0.949|1.019|

The guarded path agrees with flattened winning IDs on both archives but trails flattened timing in all six median paired comparisons. A single-pass top-two reduction could remove the additional scan. No board-level performance inference follows.
