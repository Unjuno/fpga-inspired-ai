# Stage 538 — Check the release edge in RTL

Run `python rtl538.py` with Stage 517 tools. For each adaptive design sample placements 7 and 12, seed 99, three skew patterns and 320 and 1280 ns long delays from Stage 537. All 48 replays passed. Check the release flag every cycle before the rising edge, including runs with no release. Also check offered reads, tickets, compute pops, tagged sums and result timing against the trace for 64 head 116 jobs. This is sampled functional verification.
