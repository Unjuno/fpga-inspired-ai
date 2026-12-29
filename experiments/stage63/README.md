# Stage 63 — fold binary shifts into gated FFNs

Run `source ../stage34/env.sh && python shift.py` under Stage 62 conditions.
For each channel, subtract the layer median log2 RMS from its log2 RMS,
multiply by alpha and round to integer k clipped to ±8. Divide the up
row by 2^k and multiply the down column by 2^k. The gate remains unchanged.
Maximum observed |k| was 7. Before quantization, calibration logit deviations
were below 3.82e-6. Then optionally reorder by original RMS and quantize
all FFN weights per output as in Stage 38. Products use four-bit codes,
one exponent per 32 values. No runtime shift operation needed for the
rescaling itself because it is folded into the weights.

| Alpha | Native W32 | Native W8 | Native W4 | RMS W32 | RMS W8 | RMS W4 |
|---:|---:|---:|---:|---:|---:|---:|
|0|.006712|.006664|.006793|.004076|.004069|.004107|
|.25|.003447|.003395|.003513|.003668|.003648|.003684|
|.50|.004342|.004283|.005213|.004044|.004019|.004494|
|.75|.002556|.002554|.005955|.003562|.003567|.007461|
|1|.009156|.008931|.034113|.004938|.004881|.016518|

Worst-domain KL to the dense teacher. The best observed native alpha
moves from .75 at eight weight bits to .25 at four. Full balancing
degrades every column relative to alpha zero. One checkpoint, reused
evaluation sets and descriptive comparisons. No physical cost measurement.
