# Stage 508 — Gate replay of ordered completions

Run `python mapped508.py` with the Stage 502 primitive simulation environment. Use head 116, tail seed 42 and 16 read tickets. This trace reaches four waiting early completions with eight credits. Synthesize each credit limit and replay its own memory trace against the mapped primitives. Check every externally offered request, ticket and result including ordered tags, signed sums and completion cycles. The peak column is from the reference trace.

All three mapped designs passed, with 1,745, 1,252 and 1,068 cycles respectively. RAM primitive counts of 2, 2 and 7 match the routed reports. Simulation uses zero-delay primitives and assumes an always-ready sink and no outstanding traffic at reset.
