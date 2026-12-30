# Stage 315 — Exhaustive lane exchange barriers

Run `python barriers315.py` here using the Stage 306 and 309 lane rows. Each of 70 vertices promotes four of eight lanes. Each has 16 neighbors obtained by exchanging a promoted and an unpromoted lane. Independently for each calibration objective, descend from all optima with a widest-path algorithm. Capacity is the maximum possible minimum score on a path to any optimum. Barrier is starting score minus capacity.

Also simulate steepest strict improvement from every vertex, resolving tied moves by lowest mask. Stage 309 scores are read only for transfer reporting.

Objective | Calibration maximum | Distinct greedy endpoints | Starts with higher transfer score at endpoint
--- | --- | --- | ---
Total | 3507 | 1 | 69
Reference | 1078 | 1 | 43
Greedy feedback | 1684 | 4 | 64
Full3 | 748 | 9 | 57

Every trajectory reaches its calibration maximum and every barrier is zero. Temporary losses are unnecessary on this graph. The unrestricted channel graph in Stage 311 has a different neighborhood and was sampled only. The barrier result cannot be extended to it.
