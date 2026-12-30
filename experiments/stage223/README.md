# Stage 223 — Greedy rollout with self-fed history

Run `source ../stage34/env.sh && python rollout.py && python summary.py`.
Use the first 96-token window per Stage 124 document. Start from 24
distinct 64-token prompts, generating the last 32 tokens greedily.
Recompute hidden features from the growing sequence. Check the prompt's
last hidden state against the same position in the full window. Supply
only observed prompt tokens after the first token and generated IDs
to the successor predictor. Compare bypass, Stage 215 two-token direct
mapping, Stage 220 two-tier FIFO, and that FIFO with a mandatory model
prediction after two consecutive cache selections. These are software
runs with the integer base across three seeds.

| Mode | Position matches / 2304 | Matching prefix total | Cache uses | Overrides | Mean unique IDs | Mean repeated 4-grams | Mean longest run |
|---|---:|---:|---:|---:|---:|---:|---:|
|Base|229|12|0|0|3.86|21.25|8.22|
|Single|189|23|2005|849|6.33|20.40|11.21|
|Two tiers|189|23|2062|1004|7.60|18.15|10.24|
|Cap two|244|20|1285|191|4.62|21.54|9.18|

A matching prefix ends at the first divergence. Repeated 4-grams
count occurrences beyond the first within each generated suffix.
Uncapped caches follow their own outputs on most steps. They improve
prefix length but reduce position matches compared with bypass. The
cap recovers some matches, with substantial repetition. This small
test does not establish generation quality. Position agreement after
divergence is distinct from teacher-forced next-token accuracy.
