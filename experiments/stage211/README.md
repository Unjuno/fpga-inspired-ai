# Stage 211 — Integrated narrow ROM and lookup decoder

Use Stage 207 tools with `source ../stage34/env.sh`. Run
`for b in svd direct; do for p in lut4 lut2; do python lut_bank.py "$b" "$p"; done; done`
and `python collect_lut.py`. Encode 5,208 seed-117 coefficients with
Stage 210 scalar LUTs. Replace the eight-bit ROM with a synchronous
code ROM and combinational signed byte decoder. Recompute bound
extrema from the decoded weights. Use Stage 207 backpressure and
the same 51 RTL vectors per configuration. Validate every base score,
winner, best margin and cycle count against the corresponding compressed
integer model. All passed. Compression can change winners relative
to the original eight-bit design.

The first generator also inserted the decoder in the multiplier lane,
causing synthesis driver warnings. Those runs were discarded. The
generator now edits only the bank module and checks the match count.

| Bank | Bits | LC | RAM | Median MHz | Text µs | Negated µs |
|---|---:|---:|---:|---:|---:|---:|
|SVD|4|4769|27|64.66|120.30|141.35|
|SVD|2|4671|24|64.85|117.69|137.08|
|Direct|4|4657|27|65.05|137.03|136.30|
|Direct|2|4556|24|66.17|110.24|119.68|

The 4- and 2-bit layouts free 5 and 8 blocks from Stage 207's 32.
Direct two-bit scans are faster on these 24 text vectors because
the compressed scores change early termination. Stage 210 shows the
accuracy cost over three seeds. Times use median register frequency
from three unconstrained HX8K routes. Feature extraction, activation
quantization and board I/O are excluded.
