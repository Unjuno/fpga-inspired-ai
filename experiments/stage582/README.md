# Stage 582 — Probe mixed scores at the rounding boundary

Run `python ties582.py`. For each suffix let Δ be the top count probability minus its nearest rival. At count weight a/16 put (1 + aΔ/(16−a))/2 of the neural probability on the rival and the rest on the winner. This equalizes their scores in real arithmetic. Also shift the rival probability by ±1e−14. Use the lowest ID to break ties. These synthetic votes isolate arithmetic sensitivity without measuring its natural frequency.

| Numerator | Exact FP64 ties at zero shift | Scaled disagreements | Fused disagreements |
|---|---:|---:|---:|
|4|7961|871|4056|
|8|13844|2564|5362|

Each zero-shift group contains 27865 rows. Disagreements are relative to dense Stage 569 probabilities mixed in FP64 and include rounded near ties. Both shifted conditions show zero disagreements. Exact and guarded replay agree throughout all 167190 tests. Guarded replay recomputes the row in original order whenever another unnormalized score is within 1e−12 of the fused maximum. This tolerance is empirical.
