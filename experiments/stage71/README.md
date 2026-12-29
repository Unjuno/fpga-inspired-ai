# Stage 71 — overflow before cancellation

Run `source ../stage34/env.sh && python prefix.py` in the Stage 69
environment. Use the identical dense input traces, excluding calibration.
Count outputs with any exact prefix outside signed range, including the
last prefix. Compare five fixed group orders. The largest attainable
prefix over all permutations is the sum of positive terms, and the
smallest is the sum of negative terms (including the empty prefix).
These extrema also bound every subset sum in a reduction tree.

| Bits | Final | Native | Reverse | Random 0 / 1 / 2 | Possible in some order |
|---:|---:|---:|---:|---:|---:|
|15|427317|430663|428868|430096 / 433281 / 430255|459420|
|16|9285|9285|9285|9285 / 9298 / 9285|9311|
|17|0|0|0|0 / 0 / 0|0|
|18|0|0|0|0 / 0 / 0|0|

11575296 scalar outputs per order. At 15 bits the native order hides
3346 excursions if only the final sum is checked. At 16 bits random
order 1 reveals 13 additional excursions. At 17 bits all orders are
safe for these specific aligned terms. The last column allows a different
permutation per output. It is not a single global schedule. Unseen inputs
and the effects of quantization in preceding layers remain outside this
trace analysis.
