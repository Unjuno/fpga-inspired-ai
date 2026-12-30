# Stage 533 — Verify fixed-time traces at both latency extremes

Run `python rtl533.py` with Stage 517 simulation tools. All 84 RTL traces passed for head 116, seven designs, placements 7 and 12, 320 and 1280 ns long delays, three skew patterns and seed 83. The Stage 498 testbench checks offered reads including stalled requests, tickets, pops, result cycles, tags and arithmetic on 64 jobs per trace. It replays sampled events from Stage 531. It cannot independently validate the external memory model or physical timing.
