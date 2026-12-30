# Stage 192 — Separate exception path for shared targets

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python exception.py "$s"; done` and
`python summarize.py`. Freeze the Stage 188 weight-four, 128-prefix head.
Add a linear correction for each of the 434 observed IDs below rank 127.
Train only these rows from zero for ten epochs with AdamW. The factor
weights these IDs relative to all other IDs. Factor zero denotes bypass.
Collapse unchanged logits into one log-sum-exp competitor during training.
For a target outside the bank this changes loss by a constant independent
of the residual, preserving its gradient. Evaluation uses all 2048 logits.

Each binary stores 434 × 96 little-endian FP32 residuals (166,656 bytes)
in descending training frequency order with smaller ID first on ties.
Regenerate IDs with targets(). Metrics pool three seeds. False positives
include wrong IDs even within the exception set.

| Weight | Accuracy 124 / 112 | NLL 124 / 112 | Exception hits 124 / 112 | False positives 124 / 112 |
|---:|---:|---:|---:|---:|
|Bypass|30.09% / 28.04%|3.327 / 3.386|0 / 0|0 / 0|
|1|30.07% / 28.03%|3.348 / 3.402|5 / 13|451 / 1326|
|4|29.59% / 27.54%|3.403 / 3.457|67 / 171|8738 / 24326|
|16|28.15% / 26.24%|3.606 / 3.657|105 / 307|18016 / 50366|
|64|24.75% / 22.75%|4.029 / 4.073|185 / 422|32822 / 94635|

There are 3,618 and 9,720 exception targets respectively. Increasing
weight recovers some hits but costs far more false positives and degrades
NLL throughout. This is a software feasibility test. The dense residual
alone exceeds all 16 KiB of HX8K block RAM.
