# Stage 424 — Inspecting live ownership during queue churn

Run `python stress424.py` here with Stage 422 dependencies. Exercise two
capacities, both free-space policies and three seeds. Each run drains
five traffic frames with single-context saturation, two hot contexts,
sparse uniform input, rotating bursts and dense uniform input. IDs wrap
modulo 128. Blocked inputs hold their descriptor. Delay is 1–15 cycles
for this standalone queue test.

Before each non-reset edge, walk every present chain from head to tail.
Reject invalid pointers, repeated visits, missing tails, mismatches with
the free bitmap or occupancy, and capacity overflow. Check externally
visible events against six Python FIFO lists. Ignore pointers beyond a
tail and stale storage in free nodes. Reset occurs between drained frames.

Across both variants, 129,478 vector cycles including resets passed,
covering 38,634 admissions, 27,790 full exchanges and 1,716 same-context
singleton replacements. The paired variants repeat identical traffic.
The monitor is simulation-only and this finite test is not a formal proof.
