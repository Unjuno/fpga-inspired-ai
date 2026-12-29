# Stage 105 — defer the final positive scale for ranking

Run `source ../stage34/env.sh && python rank.py` as in Stage 102.
With a bias-free output projection, scalar RMS gain multiplies every
logit by the same positive number. Compare top one and unordered top
five from topk(6) in FP32. Omit preserves the learned channel gains.
Fold_gain multiplies output weight columns by those gains, also dropping
the scalar. Rough uses the eight-entry split table without refinement.
Defer applies the scalar to all projected logits afterward as a control.

| Method | Changed first choice | Changed top-five set | Worst KL |
|---|---:|---:|---:|
|Omit|0|1|6.3724|
|Fold_gain|0|0|6.3724|
|Rough|0|0|.002051|
|Defer|0|1|2.88e-13|

40192 teacher-forced positions. Floating-point rounding can change a near
tie even under an exact algebraic identity. The positive factor matters
for probability calibration and sampling. Omission is only a candidate
for ranking. Weight folding could require another copy of tied embeddings.
No throughput claim. Stage 107 checks reduced-batch replay.
