# Stage 159 — Pack the tuned centers and assignments

Run `source ../stage34/env.sh && python pack.py`. Stage 154 now optionally
returns a snapshot of its tuned centers. Compare symmetric rounding with
one maximum per head or one per four-feature block. Evaluate only after
decoding the packed bytes. The FP32 control reproduces Stage 154 epoch
four. Pool three heads and 90,915 within-window targets from Stage 124.
NLL and teacher KL columns are sums in nats.

| K | FP32 accuracy | Global 4-bit | Block 4-bit | Block 6-bit | Block 8-bit |
|---|---:|---:|---:|---:|---:|
|16|29.61%|26.23%|28.56%|29.54%|29.61%|
|64|29.89%|2.37%|27.83%|29.81%|29.95%|
|256|30.12%|9.93%|27.55%|30.26%|30.16%|

K=256 block six-bit scores slightly above dense (30.21%) on this sample
but changes 12.84% of dense choices. No general improvement established.
The released head116.bin is K=16, six bits per coefficient. In order:
24 little-endian FP32 scales, 24 × 16 × 4 unsigned codes offset by 31,
then 24 × 2048 four-bit IDs. Both streams pack low bit first in row-major
order. Total 25,824 bytes vs 786,432 for the original FP32 output matrix.
No embedding, hidden network or scratch storage included. Use
`unpack(buf,16,6,True)` for the released binary.

Run `python -m unittest -q` here for bit order, quantization error bounds,
assignment round trips and byte-exact repacking of the frozen head.
