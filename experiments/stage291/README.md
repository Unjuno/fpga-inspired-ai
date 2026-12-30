# 291 — Center binary tags on per-channel medians

Use Stage 287 policies with three bit encodings. Sign tests the raw
hidden value against zero. Zero tests the quantized signed byte against
zero. Median tests the byte against a channel-specific integer median.
Equality gives one in all cases. Compute medians once from the first 63
inputs of each of the 319 earlier windows (20,097 vectors). Apply the
same map to all heads. Per-vector byte normalization uses all 96 channels.

|Selection / encoding|Newer reference skips|Newer greedy|Newer Full3|
|---|---:|---:|---:|
|Random 16 sign|50.90%|82.55%|36.04%|
|Random 16 zero|50.91%|82.55%|35.95%|
|Random 16 median|50.65%|80.24%|35.35%|
|Stride 16 sign|49.75%|82.34%|36.37%|
|Stride 16 zero|49.86%|82.41%|36.30%|
|Stride 16 median|51.32%|82.36%|36.25%|
|Stride 32 sign|49.95%|82.47%|36.42%|
|Stride 32 zero|49.98%|82.57%|36.34%|
|Stride 32 median|51.84%|82.68%|36.56%|
|All 96 sign|52.11%|83.31%|36.90%|
|All 96 zero|52.07%|83.26%|36.83%|
|All 96 median|52.37%|83.24%|36.84%|

At stride 32 median centering improves reference skips by 1.86
percentage points over byte zero. At random 16 it hurts all three modes.
All sign controls reproduce Stage 287 per window. Every successful
certificate was checked against dense scoring under the same mask.

```sh
source ../stage34/env.sh
python center.py fit
for s in 116 117 118; do python center.py "$s"; done
python center.py
python summary.py
```
