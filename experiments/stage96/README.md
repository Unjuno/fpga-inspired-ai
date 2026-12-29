# Stage 96 — logic-only exponential weight circuit

Run `source ../stage34/env.sh && python hardware.py` with Stage 87 tools.
Input is the nonnegative score gap quantized to 12 unsigned bits with
eight fractional bits. Multiply the code by 23 and divide by 64 with
ties to even to get the Stage 93 base-two address. Use 64 mantissas
and right shift. Compare floor and nearest with ties upward. Optionally
register the address before lookup. Output has b+1 unsigned bits.
Verify all 4096 inputs per mapped circuit against Stage 93 code, then
route HX8K CT256 with three seeds and automatic IO placement at 50 MHz.

| b | Rounding | Cells direct / pipelined | Median MHz direct / pipelined |
|---:|---|---:|---:|
|6|Floor|138 / 136|81.68 / 94.96|
|6|Nearest|153 / 153|68.91 / 93.34|
|10|Floor|185 / 190|70.37 / 92.68|
|10|Nearest|208 / 220|60.10 / 91.40|

For ten fractional bits, rounding to nearest costs 30 more cells in
the pipelined version than floor. The extra register stage raises the
input-to-result delay from one to two clocks. One new gap per clock.
These are routed estimates for the exponential path only. No physical
measurements, score computation, normalization or value product hardware.
