# Stage 187 — Small dictionaries can hide loss of coverage

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python sweep.py "$s"; done`
and `python summarize.py`. Follow Stage 185. Define rare as outside
the top 64 training targets for every budget. Rare tokens account for
9.34% of Stage 124 and 9.15% of Stage 112 targets. Rare recall counts
exact token hits among these positions. At one prefix the common
84-dimensional term cancels in exact softmax, leaving only the ID tail
to distinguish the outputs.

| B | Policy | Stage 124 accuracy / NLL | Stage 112 accuracy / NLL | Rare recall 124 / 112 |
|---:|---|---:|---:|---:|
|1|hot|27.90% / 4.097|25.24% / 4.164|1.10% / 1.08%|
|8|hot|28.64% / 3.717|26.51% / 3.785|0 / 0|
|8|split|28.11% / 3.803|25.97% / 3.874|0 / 0|
|32|hot|29.86% / 3.433|27.83% / 3.502|0 / 0|
|32|split|29.22% / 3.537|27.13% / 3.614|0 / 0|
|64|hot|29.61% / 3.329|27.66% / 3.395|0 / 0|
|64|split|29.75% / 3.413|27.84% / 3.482|0 / 0|

Across the three seeds, hot at 32 never predicted an ID outside
the top 64 on either evaluation set. Its aggregate accuracy exceeds
the Stage 177 baseline on both. Using accuracy alone to select the
smallest dictionary would miss this failure.
