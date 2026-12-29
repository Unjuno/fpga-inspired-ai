# Stage 153 — Share four-feature products across vocabulary outputs

Run `source ../stage34/env.sh && python codebook.py` here. Retrain the
three Stage 116 heads. For each of 24 consecutive four-feature blocks,
cluster its 2048 weight vectors into K FP32 centers. Use identical random
row initialization and 12 Lloyd updates. Weight uses Euclidean distance.
Activation transforms vectors by the Cholesky factor of the training
second moment plus 1e-5 I, minimizing within-block logit distortion.
Cross-block errors are omitted from that objective.

For each input, 24K four-term dots can feed 2048 sums by indexed reads.
Check lookup against reconstructed dense multiplication on 128 positions
per head/configuration. Use reconstructed multiplication for metrics.
Stage 124 text gives 30,305 within-window next-token targets per seed.
Pool 90,915 observations. CSV NLL and dense-to-approximation KL are sums
in nats. Flips count first-choice changes vs each head's dense version.

| K | Weight accuracy / KL | Activation accuracy / KL |
|---:|---:|---:|
|16|12.34% / 1.178|22.56% / 0.698|
|64|21.31% / 0.754|24.80% / 0.373|
|256|26.02% / 0.301|28.27% / 0.140|

Dense accuracy is 30.21%. All compressed versions lose accuracy.
Ideal packed storage is 24 × (4K × 32 + 2048 × log2 K) bits vs 768 KiB
for dense FP32. At K=16 this is 30 KiB. PyTorch uses int64 indices here.
This model excludes buffering, indexing logic and lookup traffic.
