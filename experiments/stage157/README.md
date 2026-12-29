# Stage 157 — Transfer and shuffle the assignments

Run `source ../stage34/env.sh && python transfer_heads.py`. Use Stage 154's
16-center method on Stage 112 text, 86,925 within-window targets per
head. The shuffled control permutes output IDs independently within
each block using seed 157, preserving initial centers and usage counts.
Tune both with the same four epochs and teacher features. Pool 260,775
observations. These texts were previously evaluated in Stage 116.

| Method | Accuracy | First-choice changes | NLL | KL |
|---|---:|---:|---:|---:|
|Dense|28.26%|0%|3.371|0|
|Learned initial|20.93%|72.31%|3.891|0.676|
|Learned tuned|27.55%|12.25%|3.423|0.052|
|Shuffled initial|0.004%|100.00%|8.543|5.685|
|Shuffled tuned|27.10%|17.89%|4.337|1.044|

Shuffled wiring recovers much of the accuracy but retains much larger
distribution error. The comparison uses one shuffle and does not show
that every random assignment will behave similarly.
