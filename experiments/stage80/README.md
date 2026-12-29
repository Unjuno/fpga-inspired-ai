# Stage 80 — bus inversion on Transformer KV writes

Run `source ../stage34/env.sh && python -m unittest -q && python bus.py`
with the Stage 61 environment and NumPy 2.3.5. Capture actual post-rotation
keys and values written by Stage 34 model A 34101, 48 channels per tensor
per layer. Quantize offline to signed symmetric 8-bit codes using per-channel
maxima of the first two training batches. On evaluation 1754 key and 2377
value codes exceeded range before clipping, out of 5787648 each.

Model a dedicated parallel bus per layer and tensor. Exclude first words
and sequence boundaries. With d changed bits across w data wires, keep the
previous inversion state for d transitions or toggle it for w−d+1 including
the flag. Use the cheaper option. Tests compare this count to direct
stateful transmission and verify reversible coding of all 255 allowed codes.

| Encoding | Plain changes | Invert 8 | Invert 16 | Invert 32 | Invert 64 |
|---|---:|---:|---:|---:|---:|
|Two's complement|36768699|30978794|32607598|33722631|34501439|
|Reflected Gray on byte|34590521|30249866|31255643|32058017|32669073|
|Sign magnitude|35729922|31008615|32251829|33150687|33755601|

Pooled evaluation changes excluding calibration. Gray with byte inversion
reduces transitions by 17.73% relative to plain two's complement but uses
one additional wire per byte. No encoding logic, capacitance, glitches,
clock power or physical energy estimate. Stage 81 measures quantization
effects when reconstructed KV values actually feed attention.
