# Stage 456 — Alternate exact scheduling and link coding

Run `python -m unittest -q` then `python alternate456.py`. Keep Stage 454 splits. Initialize with identity or Stage 447 joint order. For fixed maps, the 24 permutations per group define a shortest-path problem. Sum internal changes per group, boundary changes for each adjacent permutation pair and transitions from group 23 to group 0 across successive positions. Include reset into the first word. Condition on the first permutation and backtrack the cheapest complete path. The unit test compares 72 small random problems against enumeration.

Refit the Stage 450 basis per field on each new calibration schedule. Stop when the fixed-code scheduling step gives no strict improvement. Each subproblem is exact within its family. The combined search may settle at different local optima. Record each fitted state, the next fixed-code cost and the 24 concatenated four-digit permutations. Evaluation never selects the stopping point. Verify all signed sums against original order.

| Start | Binary final | XOR2 final | Full final |
|---|---:|---:|---:|
| Identity |2160345|1840960|1820402|
| Joint |2160345|1852425|1821692|

Convergence took one to six schedule changes. The lowest observed link count is 22.34% below original binary. Stage 457 checks the consequences inside the MAC.
