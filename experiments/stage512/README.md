# Stage 512 — Interleave terms using two accumulator contexts

Run `python terms512.py`. Allow the engine to switch flow after each accepted term. Keep one rotating four-lane accumulator bank per flow, sharing the multiplier and product pipeline. Delay ownership alongside partial products and keep a result tag per flow to cover overlapping final terms. The read-pointer low bits identify first and last terms. Rotate gives the other flow priority after each term. Sticky stays with a ready flow until the last term but switches immediately if the next term is absent.

model.csv covers all Stage 509 seeds. raw.csv records 48 successful RTL replays at seed 41 using the same native arithmetic checks. Tail median cycles for rotate and sticky are 1,432 and 1,396 at eight words, 1,090 and 1,090.5 at sixteen. The latter gains over the Stage 497 FIFO are under one percent before pricing the second accumulator.
