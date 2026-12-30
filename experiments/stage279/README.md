# 279 — Fit certificate checkpoints by dynamic programming

Run `python schedule.py` after Stage 278. Pool the three earlier head
histograms for fitting. Evaluate the frozen schedule on the newer
snapshot. Width W determines 32/W banks. Moving from rank i to rank j
costs eight words per additional candidate plus a fixed check delay,
multiplied by attempts still live after i. Include failures among live
attempts. Minimize cumulative cost over increasing rank paths ending at W.
Break ties by fewer checks then lexicographic order. Verify against
exhaustive enumeration for W up to eight.

Use Stage 267's 2,944-word baseline and count each word as one cycle.
Charge the full scan for initial positions and failed attempts. At
five additional cycles per check the newer savings are:

|W|Fitted ranks|Last only|Every rank|Fitted|
|---|---|---:|---:|---:|
|1|1|18.45%|18.45%|18.45%|
|2|1,2|23.41%|24.10%|24.10%|
|4|1,2,3,4|24.87%|26.00%|26.00%|
|8|1,3,5,8|26.01%|26.92%|27.25%|
|16|2,6,10,16|26.98%|27.13%|28.36%|
|32|3,11,19,32|27.52%|25.83%|28.96%|

At W=32 the fitted plan averages 3.30 checks and 24.91 candidates
per position. With a 64-cycle penalty it selects only rank 32.
The delays 0, 5, 16 and 64 are assumptions. This model excludes
feature extraction, projection load, anchor maintenance, rank readout
and selector drain. These estimates do not measure end-to-end speed.
