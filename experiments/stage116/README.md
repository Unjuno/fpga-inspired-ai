# Stage 116 — Does placement transfer after training?

Run `source ../stage34/env.sh && python readout.py` here. Freeze A/34101
through final RMSNorm. Seed 0 labels the original tied projection.
Train three independent untied bias-free 96 × 2048 output layers on
40,192 Stage 108 positions (including the old archive test split, now
training data). Use next-token cross entropy, AdamW at 0.01 with default
weight decay, ten shuffled epochs, batches of 512, initial std 0.01.

Evaluate only on frozen Stage 112 text. Count top-five set errors on
87,840 positions vs each head's own dense scores. For next-token metrics
use 86,925 within-window targets, excluding the last position of each
window. Metrics repeat over layouts. Take max for cumulative members
and sum loss and correct once per document. Text shares code conventions
with training and is not an independent benchmark.

Use Stage 111 six-bit screening and eight-row FP32 refinement.
Fixed retains the original graph. Refit rebuilds it from each head's
six highest coarse scores on training data. Global skips bank pruning.

| Seed | Members | Correct | Stripe d1 | Fixed d1 | Refit d1 | Refit d2 | Global |
|---|---:|---:|---:|---:|---:|---:|---:|
|0|33|21754|16157|0|0|0|0|
|116|103|24489|25954|14601|238|207|207|
|117|101|24726|32238|18504|484|468|468|
|118|105|24473|14390|14486|364|335|335|

The trained heads improve next-token accuracy here and triple observed
support. Fixed placement even trails striping for seed 118. Refit at
depth two matches global error counts for all heads. No timing measured.
