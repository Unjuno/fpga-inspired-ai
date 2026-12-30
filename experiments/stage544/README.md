# Stage 544 — Check guard and release edges in RTL

Run `python rtl544.py` with Stage 517 tools. All 48 replays passed head 116 on seed 99 at 100 MHz stimulus. Cover four guarded variants, ordinary and stressed starts, 320 and 1280 ns tails and three skew patterns. Check the armed and released flags every cycle along with requests, addresses, tickets, pops and 64 tagged sums. The testbench replays sampled timing without physical delays.
