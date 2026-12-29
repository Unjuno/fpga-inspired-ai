# Stage 171 — Learn the table indices from labels

Run `source ../stage34/env.sh && python learn.py` before rebuilding Stage
173. This creates ignored local head checkpoints. Portable packed outputs
are in Stage 173. Same data, shuffles, ten epochs and pooling as Stage 170.
Initialize 16 routing logits per output and group with 0.1 on the balanced
choice, zero elsewhere. Use temperature 0.5 and AdamW learning rates 0.03
for routing and 0.01 for centers.

Warm4 uses soft assignments for four epochs, then hard argmax with soft
surrogate gradients through epoch eight. Warm0 starts with the surrogate.
Freeze indices for the last two epochs and train centers with ordinary
gradients. The optional reserve setting is only used in Stage 177.

| Method | Accuracy | NLL | KL | First-choice changes vs dense |
|---|---:|---:|---:|---:|
|Warm0|29.53%|3.320|0.0669|21.84%|
|Warm4|29.91%|3.312|0.0722|20.35%|

Warm4 nearly matches the dense NLL (3.315) but disagrees on one in five
first choices. Learning routes adds 786,432 training logits. Inference
uses only hard indices and centers.
