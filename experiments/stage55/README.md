# Stage 55 — exact range propagation in balanced adder trees

Run `source ../stage34/env.sh && python accum.py` in Stage 53's environment.
Use its repaired FFNs and unrestricted quantization. For each output row
assume independent signed byte inputs. Compute each constant product interval
from both endpoints. Pair adjacent nodes, carrying an odd node unchanged.
Intervals add exactly over disjoint input sets. Check signed widths, random
sums and extrema. Compare original order, one shuffled column order and
per-row ascending magnitude. The random check samples inputs after reordering.

Fixed assigns every addition the signed width of the conservative symmetric
bound 128 × maximum code × row length. Level uses the largest required
output width among adders in each matrix level. Local uses individual widths.
The table sums adder output bits across six matrices and five width settings.
Each setting is a separate design.

| Weight bits | Fixed | Level original / sorted | Local original / sorted |
|---|---:|---:|---:|
|4|8147520|5786592 / 5831456|5014670 / 4434371|
|6|9091872|6713280 / 6736416|6053199 / 5790815|
|8|9995040|7620480 / 7639776|6982382 / 6784702|

At four bits, sorting saves 11.6% under local sizing but increases level cost
by 0.8%. This proxy includes one bit even for a zero sum and ignores constant
folding, routing, sign extension costs, product generation and carry hardware.
No quantized activation quality experiment here.
