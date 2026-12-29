# Stage 67 — integer block dot products and alignment

Run `source ../stage34/env.sh && python -m unittest -q && python align.py`
using Stage 61's environment. Replace each FFN down projection with signed
six-bit activation codes in groups of 16 using Stage 61 power-of-two scales
and symmetric eight-bit weights with one FP32 scale per output. Compute
12 integer dot products per output. Align to the largest activation
exponent per token minus g guard bits. Sum in int32 and restore scale.
The wide control sums scaled integer products in float64 before conversion
to float32. Rest of the Transformer stays in FP32. Zero groups use unit
scale, potentially determining the common exponent.

| Guard bits | Floor | Toward zero | Nearest even |
|---:|---:|---:|---:|
|0|3.46864e-5|3.53082e-5|3.48116e-5|
|1|3.47749e-5|3.49931e-5|3.48141e-5|
|2|3.47955e-5|3.48663e-5|3.48066e-5|
|4|3.48034e-5|3.48122e-5|3.48052e-5|
|8|3.48063e-5|3.48063e-5|3.48063e-5|

Worst-domain KL to the dense model, wide control 3.48063e-5. No monotonic
KL improvement with precision. The wide control still includes input and
weight quantization. Stage 68 isolates alignment. All differences are
descriptive on one checkpoint. Tests check shifts 0–30 across all signed
values from −65536 to 65536 and compare with independent floating references.
