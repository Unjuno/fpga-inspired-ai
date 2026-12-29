# Stage 130 — Anchor subtraction in a single bank

Run `python subtract.py` with Stage 120 dependencies. Load a signed 19-bit
anchor at reset. Register the signed 34-bit product, round at shift 16,
subtract the anchor in 20 bits, saturate to the signed key range and
select the best two with the existing ID tie rule. Signed ordering is
equivalent to Stage 129's unsigned offset encoding. Pipe 1 registers the
rounded score before subtraction and adds a cycle (three drain cycles
instead of two).

Check 64 RTL streams per design including edge pairs, signed extremes
and random streams. The initial pipelined simulation failed on its first
case with unknown intermediate registers. Resetting the score and ID
registers fixed it. Use Stage 120 HX8K routing conditions and three seeds.

| Bits | Fused LC / median MHz | Registered LC / median MHz |
|---|---:|---:|
|9|267 / 103.4|287 / 112.4|
|10|270 / 108.2|292 / 106.7|
|11|279 / 105.9|302 / 109.4|

Fused 10-bit costs 44 more cells than Stage 127's unsigned 11-bit bank.
Anchor generation, broadcast, initial buffering and merging are excluded.
These are post-route estimates. The testbench supplies the anchor externally.
