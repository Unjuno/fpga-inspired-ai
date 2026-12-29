# Stage 81 — separate reversible coding from KV approximation

Run `source ../stage34/env.sh && python quality.py` in Stage 80's environment.
Use the same fixed training maxima. Insert quantization and reconstruction
after key rotation and before attention in all three blocks. Later layers
therefore consume modified activations. Compare against the original dense
model on the three Stage 61 domains. Cells are worst-domain KL in nats.

| Signed code bits | Keys only | Values only | Both |
|---:|---:|---:|---:|
|4|5.8832e-4|1.5950e-4|6.5197e-4|
|6|2.5222e-5|5.7705e-6|3.0031e-5|
|8|1.9137e-6|3.7562e-7|2.3251e-6|

Keys alone have higher worst KL than values alone at all three widths.
For both at 8 bits, maximum top-choice disagreement was 0.0395%.
On two training prefixes of length 32, full and one-token incremental
8-bit KV inference differed by at most 4.30e-6 in logits. All three
reversible formats with byte inversion reconstructed the incremental
cache exactly. The evaluation uses FP32 dequantized tensors. No packed
attention speed, memory reduction or free-running generation measured.
