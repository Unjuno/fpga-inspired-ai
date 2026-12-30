# Stage 224 — Guard cache decisions on all Stage 124 windows

Use `source ../stage34/env.sh`, then
`for s in 116 117 118; do python guard.py "$s"; done` and
`python aggregate_guard.py`. Run `python -m unittest -q` for incremental
FIFO parity, overlapping repetitions and streak limits. Follow Stage
223 on all 319 distinct 64-token prompts. Each generates 32 IDs without
feeding reference targets. This yields 957 rollouts with repeated seed
evaluations. Each window has equal weight. Feed the prompt into the
FIFO excluding the first token as before. Reset the streak counter
and repetition history at generation start.

Base ignores the cache. Tiers always accepts a match. Cap N forces
a model choice after N consecutive cache uses. Run vetoes a third
identical ID. Gram k vetoes a suggestion completing a repeated k-gram
in the generated suffix. The base can still choose a vetoed ID, so
these are cache guards only. Matches count available suggestions,
uses count accepted suggestions including agreements, and changes
count differences from the model on the same generated histories.

| Mode | Position matches / 30624 | Prefix total | Uses | Mean distinct IDs | Mean repeated 4-grams |
|---|---:|---:|---:|---:|---:|
|Base|5832|1471|0|3.22|22.59|
|Tiers|4793|1484|28178|6.26|20.50|
|Cap 1|5479|1355|13050|3.99|21.10|
|Cap 2|5531|1389|17670|4.24|21.72|
|Cap 4|5126|1412|21326|5.20|20.60|
|Run|4956|1448|18686|7.52|18.36|
|Gram 2|5167|1445|8398|8.39|15.61|
|Gram 3|5140|1475|9867|8.68|14.96|
|Gram 4|5139|1481|11600|8.73|14.63|

Prefix total counts matches before the first disagreement per rollout.
Repeated four-grams count occurrences beyond the first. Cap 2 improves
on unrestricted use but trails bypass by 301 positions, reversing
Stage 223's small-sample advantage. All three common modes reproduce
Stage 223's first-window rows. Gram 4 cuts repeats most among these
guards, yet still averages over 14 duplicates per 29 four-grams.
The metrics describe repetition and reference agreement, not human
judgments of continuation quality. See Stage 228 for the source split.
