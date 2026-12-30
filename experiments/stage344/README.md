# Stage 344 — Native fused integer head

Build head.cpp with g++ (recorded run 14.2.0, C++17, O3, native ISA) in a temporary directory. Both arms use the same 128 shared prefixes and three suffix groups. Final packs a 32-bit mask, selects the newest closest of four anchors, evaluates the 32 candidates and checks the final upper bound. On failure it uses nth_element for the unmasked top 32 and rank-33 cutoff. The dense arm has no cache and needs only a masked maximum. Score keys use signed 64-bit arithmetic. The strict integer threshold is equivalent to a key greater than 2048 times the bound.

Use Stage 341 prompts and KV setup with four alternating orders, including projection, native calls and feedback in the rollout timer. Tag quantization is duplicated. Compare within stage because machine load and head implementations change.

Mode | Dense ms | Final ms | Median paired final/dense
--- | --- | --- | ---
Reference | 20.973 | 22.826 | 1.0560
Greedy | 21.769 | 22.423 | 1.0501
Full3 | 22.107 | 23.434 | 1.0478

All IDs match. The native certificate path still adds about five percent to rollout time. Stage 345 tests sharing input quantization.

```bash
source ../stage34/env.sh
python native344.py
python ../stage341/report.py
```
