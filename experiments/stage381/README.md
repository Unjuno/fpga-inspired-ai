# Stage 381 — Split prefix scans and position-parallel attention

Keep the Stage 378 eight-lane page scheduler, suffix rotation and ordered
FP32 reductions. Test three cumulative changes to indexed attention.

1. Split the fixed 64-position prefix from the suffix for score and value
   loops. This also moves the peak reduction to a separate pass.
2. Compute the two query heads sharing a KV head together so they can reuse
   each loaded vector.
3. Store prefix keys channel-major. Broadcast one query component to 16
   positions at once with AVX-512. Accumulate the 24 components in order.
   Values and generated keys keep their original layout.

The implementation lives in stage378/prefix.h and layouts 4–6 of paged.cpp.
The transposed layout requires the matching pack function. Build with
Stage 350 flags including disabled FP contraction. Use the Stage 378 CPU
environment and run here to regenerate both Stages 381 and 382.

```sh
source ../stage34/env.sh
python prefix381.py
```

Test seeds 116–118 on the first block of 64 Stage 352 prompts with equal,
spread and ID 32 stop profiles, pages 4/8/16 and budgets 128/256.
All 270 trials matched unconstrained refill IDs. All 216 paged trials
matched every final normalized incremental hidden word against dense
execution on the same schedule. Unused trace entries were zero padded.
A NaN-filled suffix pool and finite trace checks help catch unwritten reads.
Counts in words refer to unequal 32-bit elements. Timing includes tracing
here and is excluded from performance comparisons.
