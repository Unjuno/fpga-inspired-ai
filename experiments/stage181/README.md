# Stage 181 — Stress the prefix bound beyond repository text

Run `source ../stage34/env.sh && python stress.py`. Use Stage 112 uniform
ID windows through the frozen model, negate those final hidden features,
or draw independent standard Gaussian features of the same shape.
Negation and Gaussian inputs are synthetic stress cases. Test Stage
179's leader bound on 30,720 positions per head per condition.

| Input | Multi-member prefix wins / 92,160 | Mean survivors | Maximum |
|---|---:|---:|---:|
|Uniform IDs|0|6.48|86|
|Negated features|55657|300.41|1550|
|Gaussian|3522|67.96|1960|

The bound preserved every winner. Omitting all multi-member prefixes
would fail frequently on negated features. A fixed six- or eight-entry
candidate buffer is insufficient even for uniform IDs. Hardware must
support overflow or backpressure for exactness.
