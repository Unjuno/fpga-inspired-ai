# Stage 530 — Compare delayed refill with and without credits

Run `python route530.py` then `python report530.py` for the timing tables from Stages 525, 528 and 530. Same device, head, depth and placement seeds as Stage 528. Combine Stage 529 cycles with this stage's median MHz. Include the two deferred limit-three designs from Stage 528.

| Policy | Cells | MHz | Even µs | Late on 0 µs | Late on 1 µs |
|---|---:|---:|---:|---:|---:|
|Strict|856|109.97|9.81|9.69|9.74|
|Unlimited bypass|857|106.89|9.90|10.49|10.55|
|Limit three|867|105.95|10.08|10.03|10.03|
|Limit three with parallel valid|861|107.51|9.94|9.88|9.88|

Strict benefits from removing the same-cycle refill path and has the lowest estimates here despite extra cycles. The advantage over the parallel credit design is under 2% and the placement ranges overlap. All estimates assume memory latency and refusal durations scale with the clock. A fixed-time memory sweep would test whether that ranking survives. No external interface timing or board measurements.
