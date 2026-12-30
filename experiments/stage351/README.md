# Stage 351 — Fused trajectory verification

Run both Stage 350 fused paths over all Stage 329 documents, three heads and three modes. For each window compare the two generated token sequences and compare the cached path with Stage 340 IDs and skip decisions. This checks the native rounding, masking and cache logic on the observed trajectories.

Across 35,424 positions, no winning IDs or skip flags changed. The certificate path skips 20,191 scans. These are differential tests of outputs. The hidden features are not guaranteed bit-identical.

```bash
source ../stage34/env.sh
python check351.py
```
