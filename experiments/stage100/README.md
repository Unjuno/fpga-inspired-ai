# Stage 100 — integer online state with shift-only corrections

Run `source ../stage34/env.sh && python -m unittest -q && python integer.py`
under Stage 99 conditions. Use 16-token tiles, q=64 and ten fractional
bits. Quantize values to signed symmetric eight-bit codes with per-channel
scales from the first two Stage 34 A training batches. Pack 24 numerator
components and one denominator into signed int32 state per query head.
Update via floor or nearest-even right shifts. Guard bits scale both
terms before addition. Score computation and final normalization are FP32.
Tile products of integer codes use CPU FP32 matmul with absolute partial
sums bounded by 16 × 1024 × 127, within exact FP32 integer range.

| Guard bits | Floor forward / reverse | Even forward / reverse |
|---:|---:|---:|
|0|2.185e-6 / 2.506e-6|2.140e-6 / 2.533e-6|
|2|2.142e-6 / 2.529e-6|2.130e-6 / 2.521e-6|
|4|2.132e-6 / 2.523e-6|2.129e-6 / 2.521e-6|

Worst-domain KL. Extra bits improve forward KL slightly but reverse
floor does best at zero guard bits. peaks.csv records observed state
magnitudes. For four guard bits, maximum denominator 754352 and absolute
numerator 59264240. Tests cover signed shifts and single-tile behavior.
The experiment combines value quantization with state rounding, so the
difference from Stage 99 cannot be attributed to rounding alone.
