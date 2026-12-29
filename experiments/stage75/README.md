# Stage 75 — interleave tokens to smooth replay bursts

Run `source ../stage34/env.sh && python interleave.py` in Stage 74's environment.
Freeze eight-lane groups, 4-cycle service at 15 bits and 16-cycle service
at 16 bits. Each token has twelve tiles. Serial processes every tile of
one token before the next. Transpose processes tile j for all tokens within
a window before tile j+1. Skew instead issues tile (j+t) mod 12 for local
token t. Verify every tile appears once and the retry count is unchanged.

| Bits | Grouping | Serial | Transpose 16 | Skew 16 |
|---:|---|---:|---:|---:|
|15|native|24.512%|16.827%|10.992%|
|15|overlap|0.719%|4.988%|0.110%|
|16|native|3.043%|1.668%|1.403%|
|16|overlap|0.003%|0.152%|0%|

Extra simulated cycles including drain over the primary tile count, pooled
over nine streams, capacity four including service. With overlap grouping,
transpose can align frequently retried tiles and worsen stalls. At capacity
one, skew 16 at 15 bits with overlap also loses to skew 8 (6.118% versus
5.017%). Assumes all window inputs already available, e.g. prefill.
No charge for buffer fill, multiple live tokens, address generation or
restoring output order. This does not model single-stream serial decoding.
