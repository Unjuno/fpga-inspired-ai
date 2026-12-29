# Stage 155 — Wire correlated features into the same table

Run `source ../stage34/env.sh && python grouping.py`. Before activation
clustering, start each group at the lowest unused index and add features
maximizing summed absolute cosine similarity to its members. Use training
features or weight columns. Dissimilar minimizes the training criterion.
Undo the permutation on reconstructed weights. Random uses seed 155.
No center tuning. Same test and pooling as Stage 153.

| Order | K=16 accuracy / KL | K=64 accuracy / KL |
|---|---:|---:|
|Original (153)|22.56% / 0.698|24.80% / 0.373|
|Random|21.40% / 0.678|24.62% / 0.376|
|Similar|23.21% / 0.354|26.25% / 0.176|
|Dissimilar|19.81% / 0.837|24.42% / 0.502|
|Weight columns|24.14% / 0.409|26.28% / 0.236|

Similar features yield the lowest KL here. Weight grouping yields
slightly higher accuracy. Only one random permutation is tested.
