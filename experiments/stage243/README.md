# 243 — Paired variation across repository stages

Run `python paired.py` with NumPy. Pair by source, window and head seed
against Stage 224 base or Stage 242 mode −1. For each dataset and source
type, sample 12 source stages with replacement 10,000 times (seed 243).
Keep their windows, heads and paired outcomes together. Divide each
resampled total by sampled positions for accuracy or sampled rollouts
for prefix and repetition. CSV low/high are percentile endpoints (2.5%,
97.5%). Positive and negative count source stages by signed difference.

|Prompt-only minus base|Earlier (241)|Newer (242)|
|---|---:|---:|
|Position accuracy, percentage points|+0.13 [−0.57, +1.01]|+0.47 [−0.32, +1.21]|
|README matches|+104|+113|
|Python matches|−63|+33|
|Mean prefix tokens|+0.34 [+0.17, +0.58]|+0.38 [+0.24, +0.47]|
|Mean repeated four-grams|−4.06 [−4.75, −3.46]|−3.91 [−4.78, −3.08]|

Accuracy intervals span zero. Every source stage reduces repetition
when pooling code and prose. These are exploratory intervals on small,
related clusters after policy selection. The proxy metrics cannot
establish general language quality.
