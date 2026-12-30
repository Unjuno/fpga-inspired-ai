# Stage 497 — Credit windows for variable-latency operand reads

Run `python model497.py` with NumPy. Replace the immediate operand assumption of Stage 490 with one 32-bit request port, one response port and a circular window. Each read claims a slot from acceptance until in-order delivery to the folded multiplier. The memory returns its ticket with the data. A response becomes consumable on the next edge. Reuse a retiring slot immediately. Reset requires memory to discard old responses. All responses are unique, correct and at least one cycle late. No output stalls.

Two saturated producers contribute 32 jobs each. Alternate flows and issue four reads per job with a descriptor handoff cycle. The first request is offered at cycle two. The engine consumes at most once per four cycles and produces a tagged result eight edges after each fourth delivery. Vary window depth and seeds 41–44. Fast and fixed cases have deterministic delays without refusals. Jitter draws 1–24 cycles uniformly. Tail draws 64 cycles with probability 0.08 and three otherwise. Both random cases add 0–3 refused cycles per read, shared across depths. Earliest due response wins ties by request order. Blocked counts engine-ready cycles with later data buffered behind an absent head. Overtakes count returns with older requests pending.

| Slots | Fast (1) | Fixed (12) | Jitter | Tail |
|---|---:|---:|---:|---:|
|1|1033|3339|3986.5|2491.5|
|2|1033|1679|2342.5|2034|
|4|1033|1044|1400.5|1848|
|8|1033|1044|1052|1453.5|
|16|1033|1044|1052|1098|

Median cycles through the last result. Tail benefits from the full tested window while fixed saturates at four. These are synthetic delays, not measured DRAM traces.
