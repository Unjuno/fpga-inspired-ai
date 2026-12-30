# Stage 213 — Gate correction by the outside winner

Use `source ../stage34/env.sh`, then
`for s in 116 117 118; do python eligibility.py "$s"; done` and
`python report_gate.py`. For each training position find the best
unmodified ID. Count wins and correct wins by ID. Permit correction
only if this ID won at least 16 times and its empirical training
precision is at most the threshold. The 100% control permits all IDs.
This gate can use the outside winner before the final 434 program
entries in Stage 207. A dense permission bitmap would cost 256 bytes.
Evaluate Stage 210 four-bit LUT banks. Every base winner in these
evaluation sets was outside the exception bank.

| Precision cutoff | Observed calls | SVD hits / lost | Direct hits / lost |
|---:|---:|---:|---:|
|1%|0.43%|1 / 24|1 / 14|
|2%|3.24%|21 / 240|12 / 20|
|5%|4.21%|25 / 325|19 / 100|
|10%|17.88%|60 / 1591|52 / 261|
|20%|53.75%|114 / 1890|62 / 281|
|All|100%|226 / 3240|89 / 323|

Across the repeated 351,690 positions, the 2% direct gate gives
the smallest net loss in this sweep, eight correct answers. It also
loses 77 of the 89 new hits. No tested gate beats bypass in total
accuracy. Thresholds are exploratory and the same training positions
were used to learn the base model and estimate winner precision.
Call fractions use software replay, without a hardware timing claim.
