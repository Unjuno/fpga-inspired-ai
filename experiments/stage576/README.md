# Stage 576 — Certify a winning token before running the neural expert

Run `python win576.py`. The interface returns one winning ID per context. For count probabilities p and network probabilities q, scores are w p + (16−w) q. Let Δ be the gap between the top two count probabilities. No rival can gain more than 16−w from the network. If w Δ exceeds 16−w by more than 1e−12, return the count winner. At w=16 return the stored first maximum even on ties. Other rows compute the neural softmax and stream scaled counts and overrides through a C++ maximum reducer. Only strict improvements change the first maximum. The network still produces a dense row for these unresolved cases.

Compare to full neural execution and Stage 569 count rows for seed 201. All three policies match the reference IDs in both the simple and margin paths.

| Policy | 329 skipped before → after / 11316 | 364 skipped before → after / 32660 |
|---|---:|---:|
|Five weights|3109 → 4625|8682 → 13154|
|8/16 override|7733 → 7733|23472 → 23472|
|14/16 override|3735 → 5493|10378 → 15322|

The bound only certifies the winner. It does not recover probabilities for likelihood scoring or sampling. Rounding and neural batch shape changes can matter for unresolved near ties.
