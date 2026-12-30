# Stage 436 — Mapping active masks to source lanes in RTL

Run `python map436.py` here with Stage 407 Icarus and iCE40 dependencies.
Given eight valid bits, emit a four-bit active count and eight three-bit
source indices in ascending order with zero padding. Ignore the first
output while the pipeline fills. Test all 256 masks back to back against
an independent sequential scan. Both designs passed.

Rank computes a running count and writes each active index to its rank.
ROM stores 256 precomputed 28-bit mappings. Three HX8K CT256 routes at
a 50 MHz target used 124 logic cells and no RAM for rank, versus 10
cells and two RAM blocks for ROM. The mapper-only clock estimates had
medians of 63.89 and 625.39 MHz respectively.

The ROM result excludes the asynchronous path from memory outputs to
pins from its internal clock limit. It cannot establish usable system
frequency. Stage 438 adds a clocked consumer. No physical board or
Transformer arithmetic was included.
