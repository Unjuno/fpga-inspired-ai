# Stage 399 — Sensitivity to charging for CPU time

Run `python replay399.py` here. For each weight w use elapsed ns plus
w times process CPU ns. Fit global and bucket actions exclusively from
Stage 397 by median paired score relative to bulk. Compare on the 162
Stage 398 fixed-action groups. The independent adaptive timings from
Stage 398 are excluded from the replay. This avoids measuring the same
selection twice and omits real dispatch overhead.

At w=0 the global choice is s4. Replay gives a median wall ratio of 1
and CPU ratio of 0.788. At 0.25, 0.5, 1 and 2 every bucket and the
global rule choose s2. At 4 the stop bucket switches to bulk. At 8 only
the heavy bucket keeps s2. No weight improved the median composite
score over its global rule. Many pairs reuse the identical observation,
so ties dominate. These arbitrary weights quantify sensitivity only.
