# Stage 490 — Connect tagged dispatch to a folded head

Run `python integrated490.py` with the Stage 489 environment and Icarus. Feed the single multiplier from Stage 477 through a combinational testbench memory indexed by job and beat. Each flow has 512 addressable groups from Stage 364 block 1 or 3. Keep the tag on the fourth beat until result delivery. The next job may start before its predecessor returns. The output sink always accepts.

Replay all four patterns at traffic seed 11 across six policies and three frozen heads. Check each grant, output cycle, returned tag and all four signed sums against original integer references. All 72 runs passed, 27,648 tagged jobs in total. Each run took 6,166 cycles excluding reset. The combinational memory assumes same-cycle operand availability. A synchronous store needs different timing.
