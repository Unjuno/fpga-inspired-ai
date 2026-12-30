# Stage 188 — Reweight rare targets at fixed prefix capacity

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python weighted.py "$s"; done`
and `python summarize.py`. Use Stage 185 hot with a weighted mean
cross-entropy per minibatch. Give targets outside the top 64 training
IDs weight 1, 4 or 16 and all others weight 1. Evaluate unweighted.
The 128-prefix controls reproduce the Stage 185 binaries byte for byte.
Expanded exports use the Stage 177 format.

| B | Weight | Stage 124 accuracy / NLL | Stage 112 accuracy / NLL | Rare recall 124 / 112 |
|---:|---:|---:|---:|---:|
|64|1|29.61% / 3.329|27.66% / 3.395|0 / 0|
|64|4|29.73% / 3.386|27.85% / 3.450|0 / 0|
|64|16|29.82% / 3.672|28.09% / 3.736|0.16% / 0.18%|
|128|1|29.73% / 3.263|27.73% / 3.323|0.08% / 0.08%|
|128|4|30.09% / 3.327|28.04% / 3.386|2.16% / 2.34%|
|128|16|27.69% / 3.631|25.85% / 3.687|3.51% / 3.84%|

At 64, every rare target shares a single prefix with the 64th ID.
Increasing loss weight to four failed to recover any rare hits.
At 128, IDs ranked 65 through 127 have individual prefixes. Weight
four improves pooled recall and accuracy but raises NLL. Weight 16
predicts rare IDs over 20% of the time on both sets, more than twice
their observed share. This trades frequent-token accuracy for recall.
