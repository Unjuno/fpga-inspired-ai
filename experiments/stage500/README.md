# Stage 500 — Does returning ready data early help?

Run `python port500.py`. Reuse Stage 497 jitter and tail draws. Allow a return every one, two or four cycles, starting at cycle zero. Compare strict request order, minimum due time among pending reads, and oldest ready request. Ordered can idle even if a later response is ready. Oldest ready can bypass a missing head but gives it priority immediately on availability.

Ordered and oldest ready match total cycles in all 120 paired comparisons. Minimum due time is slower than ordered in 2/40, 16/40 and 25/40 comparisons for periods 1, 2 and 4 respectively, and faster in none. For jitter at depth four and period four, median cycles rise from 1,464 to 1,560. A delayed head can lose a scarce port opportunity to a later request. This result is specific to in-order consumption and the tested port schedules.
