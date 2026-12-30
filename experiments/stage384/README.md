# Stage 384 — Direct transposed prefill and cap-aware reservation

Use the Stage 381 AVX-512 CPU environment. Run here for Stages 384–385.

```sh
source ../stage34/env.sh
python direct384.py
```

The direct path exposes a transposed key view to PyTorch while writing values
in ordinary order. The resulting compact buffer feeds Stage 381 SIMD.
The sized path changes the 128-slot suffix pool to eight times the per-lane
page-rounded maximum generated KV length (cap minus one). Guard also changes
the allocator reserve from four pages to the batch maximum declared need.
No future token stops enter the calculation. Stage 378 layout 7 and Stage
374 replay implement this policy. Pages contain eight positions.

Compare Stage 364 blocks 0–2 and integer head seeds 116–118 on the same
Transformer A backbone. Dense uses a 256-slot control schedule with private
KV for hidden capture. Pack converts dense prefixes after prefill. Both
are compared against unrestricted refill for IDs. All 180 runs matched
IDs. Pack also matched dense hidden words. Direct and both derivatives
changed FP32 values, with 1,699,649 differing incremental words per policy
across the 36 cases. Changing the key stride also changes the tensor read
by prefill attention. Backend selection was not instrumented.

prefix_words and y_words repeat the case-level comparison of direct versus
packed cache and final prefill output on every row. trace_words compares
that row's incremental hidden trace to dense. The scheduled steps, stalls
and makespans were checked against length replay. See Stage 386 for a
different storage strategy that preserves bit patterns.
