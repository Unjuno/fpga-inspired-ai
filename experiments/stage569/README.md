# Stage 569 — Precompute the training suffix distributions

Run `python rom569.py` using Stage 568 settings. Store the smoothed unigram distribution and build each longer observed suffix from its immediate shorter suffix. At inference the longest known suffix suffices because missing orders pass through the shorter distribution. A four-token match provides the seen flag. Store the maximum probability and first winning ID per row, compute the gate and gather a writable batch of FP64 distributions. Table construction is offline. This is a CPU array inspired by ROM lookup.

| Policy | 329 full / sparse ms | Ratio | 364 full / sparse ms | Ratio |
|---|---:|---:|---:|---:|
|Five weights|528.4 / 510.3|1.035×|1508.7 / 1548.4|0.974×|
|8/16 override|547.4 / 257.8|2.123×|1384.1 / 591.0|2.337×|

The lookup share of full evaluation falls to 8.4–9.5%. Five-weight skipping slows down on 364. This implementation still clones the batch of count distributions in its sparse path. Stage 571 measures the storage cost and checks the lookup rule.
