# Stage 398 — Testing adaptive dispatch on separate prompts

Run Stage 397. Freeze its table before timing Stage 364 blocks 0–2 and
head 117. Add fixed cap 16, alternating caps 4/28 and stop ID 10 at cap
32 to the original six profiles. The prompt windows and integer head
differ from calibration. The backbone and repository text domain recur.

Run the five fixed actions and a fresh adaptive call in six rotating
orders. The outer timer includes dispatch and the Stage 393 wrapper.
First measures internal completion of the first input-order group, whose
size varies across actions. CPU is process CPU time summed over threads.
All 972 timed outputs and all warmup hidden traces matched bulk.

| Action | Wall / bulk | First / bulk | CPU / bulk |
|---|---:|---:|---:|
| q2 | 0.747 | 0.171 | 1.350 |
| s2 | 0.638 | 0.291 | 1.172 |
| q4 | 0.754 | 0.397 | 2.031 |
| s4 | 0.583 | 0.527 | 1.745 |
| Adaptive | 0.589 | 0.347 | 1.211 |

Relative to the calibrated global s4, adaptive wall time was 1.021× in
the median and faster in 69/162 pairs. First completion was 0.835× and
process CPU was 0.786×. Both use width 16. Adaptive improved wall time
on the one-outlier profile (0.908×) but lost on uniform (1.038×).
Medians are taken on paired ratios. Even identical selected actions
experience timing variation. CPU time does not directly measure energy.
