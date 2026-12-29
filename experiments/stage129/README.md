# Stage 129 — Center from the first bank cycle

Run `source ../stage34/env.sh && python anchor.py` here. Take one score per
bank in placement order and subtract the first score, maximum, or floor
mean of those 16 rounded scores. Add half the key range and clamp to
unsigned. Use the same Stage 128 inputs and deterministic refinement.
For each position add a synthetic integer offset in [-4096,4096] and
assert that centering exactly cancels it before clamping. All three
statistics commute with a common integer translation in widened arithmetic.

| Anchor | 8-bit errors | 9-bit | 10-bit | 11-bit |
|---|---:|---:|---:|---:|
|First|42579|22733|12073|6|
|Maximum|38135|22740|12103|6|
|Mean|32931|1038|6|6|

Each cell covers 91,872 head-position pairs. At 10 bits mean centering
matches the unshifted 11-bit control's error count. The maximum puts the
eighth score at the floor 13,333 times at 10 bits. Width selection here
uses the evaluation results, and placement changes can alter the prefix.
