# Stage 487 — Reserve capacity and arbitrate two competing producers

Run `python policy487.py` then `python report487.py` with NumPy 2. Stage 422 pooled six linked queues with one ingress. Here two independent producers offer four-beat jobs simultaneously. One admission per edge, alternating on ties. Eight total descriptor slots. Reserve R limits either flow to 8−R slots, so R=4 gives fixed equal quotas and R=0 fully shares space. Reuse a departing slot immediately. Newly admitted work becomes issuable next cycle.

One folded multiplier starts a job every 16 cycles when busy. Last result arrives 20 edges after issue. Compare round robin, longest admitted queue (ties use round robin), longest with a three-service cap when both wait, and oldest admission. Each flow retains FIFO order. Use 24 frames of 256 cycles and seeds 11–14. Balanced offers 8+8 jobs in staggered bursts, skew 14+2 together, rotate alternates 15+1 and 1+15, probe delays the lone job within each 15+1 frame. Jobs within a burst are released four cycles apart. Blocked work stays upstream without delaying later release timestamps.

| Probe round robin | Mean blocked producer cycles, both flows summed | Mean light-flow p95 wait |
|---|---:|---:|
| Fixed 4+4 |3666|15.5|
| Shared |1581|29.75|
| Reserve one each |2026|15.5|
| Reserve two each |2573|15.5|

Wait runs from release to issue. Stalls count offered but ungranted cycles per producer. A skip is another job issued while this flow has admitted work. In skew with R=1, light-flow mean p95 is 42.25 cycles for round robin, 232.75 for longest and 74.5 for capped longest. Worst consecutive skips across all workloads are 1, 14 and 3 respectively. All policies finish at the same cycle for a given trace. They redistribute delay and backpressure under this fixed service load. Percentiles use the higher order statistic per seed before averaging.
