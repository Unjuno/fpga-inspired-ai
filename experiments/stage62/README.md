# Stage 62 — offline lane assignment before block quantization

Run `source ../stage34/env.sh && python order.py` under Stage 61 conditions.
Sort each layer's channels by RMS or peak magnitude over the first two
Stage 34 A training batches (seed 34101). Apply the same permutation to
gate and up rows and matching down columns. Compare native and three
random orders. No runtime sorting. On one calibration batch the largest
unquantized logit difference from original was below 4.77e-6.

| Bits | Group | Native | Random | RMS | Peak |
|---:|---:|---:|---:|---:|---:|
|4|8|.000969|.000941|.000673|.000970|
|4|32|.006712|.006123|.004076|.002857|
|4|64|.013372|.010450|.007701|.007446|
|6|8|.000021|.000030|.000032|.000047|
|6|32|.000085|.000089|.000129|.000122|
|6|64|.000158|.000207|.000219|.000198|

Worst-domain teacher KL per order, averaged across seeds for random.
Peak sorting helps at four bits with groups of 32 and 64, while both
calibrated orders lose to native at six bits for every tested group.
No inference about unseen models or hardware routing.
