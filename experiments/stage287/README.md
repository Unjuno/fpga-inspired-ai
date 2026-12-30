# 287 — Subsample activation signs

Stage 284's four-entry FIFO, Hamming selector and exact Stage 281
certificate. Each mode has 61,728 positions from 643 prompts, three
heads and 32 predictions. Sample a regular stride starting at channel
zero, a contiguous prefix, or a prefix of a fixed permutation (PyTorch
seed 287). Ties prefer the newest anchor. Only the signature is reduced.
The projection tables and dense verification stay unchanged.

|Selection|Reference skips|Greedy skips|Full3 skips|
|---|---:|---:|---:|
|Stride 8|47.56%|83.13%|35.77%|
|Stride 16|50.46%|83.25%|36.40%|
|Stride 24|51.55%|83.70%|36.49%|
|Stride 32|50.60%|83.42%|36.44%|
|Stride 48|51.84%|83.88%|36.77%|
|All 96|52.85%|84.11%|36.90%|
|First 16|49.21%|82.03%|35.65%|
|First 32|51.75%|83.51%|36.47%|
|Random 16|51.76%|83.51%|36.18%|
|Random 32|52.37%|83.90%|36.71%|

Eight signs trail all 96 by 0.98 percentage points under greedy
decoding but by 5.29 with reference inputs. Increasing the stride
sample count from 24 to 32 hurts all three modes. These two selections
are not nested. Random uses one permutation, limiting generalization.
Full3 forbids repeated generated trigrams.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python subsample.py "$s"; done
python subsample.py
python ../stage283/summary.py 287
```
