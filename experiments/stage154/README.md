# Stage 154 — Distill into shared centers with wiring fixed

Run `source ../stage34/env.sh && python tune.py`. Freeze Stage 153 activation
assignments and train centers on the original training features against
dense soft targets. Use four epochs of Adam at 0.002, batches of 512,
shuffle seed 154. No test labels enter optimization. Same 90,915 target
observations and reconstructed projection evaluation as Stage 153.

| K | Initial accuracy | Epoch 1 | Epoch 4 | Epoch 4 flips | Epoch 4 KL |
|---:|---:|---:|---:|---:|---:|
|16|22.56%|29.01%|29.61%|11.88%|0.05185|
|64|24.80%|29.82%|29.89%|5.54%|0.01028|
|256|28.27%|30.01%|30.12%|2.08%|0.00094|

Accuracy approaches the 30.21% dense reference while predictions still
differ. The smallest model changes nearly one first choice in eight.
Training reconstructs dense weights and does not measure inference speed.
