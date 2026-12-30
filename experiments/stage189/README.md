# Stage 189 — Integer evaluation under a prefix budget

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python budget_integer.py "$s"; done`
and `python summarize.py`. Use Stage 178 integer prefix and suffix sums
on Stage 185 hot heads and Stage 188 weighted heads. Argmax uses raw
integers. NLL uses the reconstructed scale. Flips compare to FP32 on
the same features. Pool the same targets as Stage 185.

| Budget | Weight | Stage 124 accuracy / NLL | Stage 112 accuracy / NLL | Rare recall 124 / 112 |
|---:|---:|---:|---:|---:|
|128|1|29.78% / 3.263|27.74% / 3.323|0.04% / 0.03%|
|128|4|30.02% / 3.329|28.09% / 3.388|2.13% / 2.38%|
|128|16|27.39% / 3.635|25.59% / 3.690|3.48% / 3.75%|
|256|1|29.25% / 3.231|27.26% / 3.301|0.02% / 0.04%|
|512|1|29.64% / 3.271|27.63% / 3.331|0.01% / 0.03%|

Fourfold weighting at 128 retains most of its rare recall improvement.
Increasing capacity alone leaves rare recall below 0.1%. Even when
aggregate accuracy is close, individual winners can change. At 128
with weight four, 3,677 of 90,915 and 10,774 of 260,775 winners flipped.
Stage 186 timing covers only weight one, seed 117. These evaluations
use a software integer model.
