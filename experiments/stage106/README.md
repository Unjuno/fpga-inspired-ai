# Stage 106 — Can near ties flag top-k errors?

Run `source ../stage34/env.sh && python margin.py` here. Compare unordered
sets after taking the first k of k+1 sorted scores with and without the
final scalar RMS factor (A, seed 34101). Count hypothetical retries when
the k to k+1 gap divided by max(abs(top score), 1e-12) is at most threshold.
Bad gap extrema use -1 for empty samples.

Across 109,056 frozen Stage 85 positions no sets changed. For k = 1, 5,
10, 32 a threshold of 1e-6 flags 0, 2, 3, 16 positions respectively.
All are unnecessary here. This corpus cannot establish recall.
The initial run live.csv used Stage 46–79 texts as of e7792c3 (109,248
positions, also zero changes). See Stage 85 for the input correction.
