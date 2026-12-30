# Stage 420 — Shared ingress ahead of private queues

Run `python hybrid420.py` here with Stage 415 Python dependencies. Hold
total slots constant at 12, 24 or 48. Assign equal private depth d to
six contexts and give the remaining slots to a shared input queue.
After each RR issue, transfer the oldest pending request whose bank has
space. Admit at most one new request after transfer. A newly admitted
request cannot transfer in the same cycle. Check per-context order and
drain all 96 requests. Skips count transfers past a blocked head.

| Slots | Private depth | Shared slots | Phase median cycles | Mixed median cycles |
|---|---:|---:|---:|---:|
| 12 | 1 | 6 | 273 | 186.5 |
| 24 | 1 | 18 | 198 | 180.5 |
| 24 | 2 | 12 | 202.5 | 181 |
| 24 | 3 | 6 | 219 | 181.5 |
| 48 | 1–7 | 42–6 | 193.5 | 179–180.5 |

At 24 slots, allocating 18 entries to the shared front reduced the phase
median from the all-private 256.5 toward the all-shared 193. At 48 slots
the extra transfer stage gave no median improvement over private queues.
This model assumes single-cycle eligibility search. Stage 421 measures
the cost of implementing that assumption for two configurations.
