# Stage 509 — Split the read window into two local rings

Run `python local509.py` with NumPy. Reuse the Stage 497 four delay profiles, seeds 41–44, 64 independent jobs and alternating saturated producers. Each flow owns half the word slots. Each consumed term immediately frees its own ticket. A full destination ring can still block the common request port. Responses can arrive out of order. Within each flow, jobs and terms retain order. Across flows the sink must accept tagged results in either order.

When both heads qualify, select by round robin. First requires the first word. Full requires all four. Prefer chooses a full group if possible and otherwise accepts a first word. Once launched, a job holds the multiplier until its fourth term. Blocked counts ready cycles with buffered data and no eligible term. Full stalls count cycles when the next request cannot obtain its local slot. Changed counts completion positions differing from global dispatch order.

| Words | Policy | Jitter median cycles | Tail median cycles |
|---|---|---:|---:|
|8|First|1052|1457.5|
|8|Full|1124|1562.5|
|8|Prefer|1052|1447.5|
|16|First|1052|1188.5|
|16|Full|1062.5|1149|
|16|Prefer|1052|1138|

At sixteen words none matches the Stage 497 global FIFO's 1,098 tail cycles. Fixed partitioning and nonpreemptive execution can waste opportunities even with a simpler selection rule.
