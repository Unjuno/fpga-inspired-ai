# Stage 364 — Tail padding and ordered retirement

Use 355 disjoint windows from Stage 347–358 README and Python files at commit 728a790873da9064c8bbe51397849f595da1bf22. Each mode processes all windows in document order. Use one, four or eight streams, duplicating the last request zero, one or five times to fill the final group. Verify all padded outputs match the last real request, restore input order, discard padding and compare every real ID against both the same-width direct path and single-stream direct.

Three heads and three feedback modes cover 102,240 predictions per configuration. There are zero changed IDs for either comparison, including the final partial groups. This checks observed trajectories without proving arbitrary concurrent schedules correct.

Streams | Native pingpong speedup | Native dual speedup | Pingpong useful predictions/s
--- | --- | --- | ---
1 | 1.731 | 1.291 | 21201
4 | 1.693 | 1.596 | 34504
8 | 1.579 | 1.675 | 32126

Median paired ratios compare against direct Python feedback at the same width across nine head/mode combinations. Rates divide 11,360 real predictions by median elapsed seconds. Include the time spent on padding, prefill, decoding and draining. Slot allocation, compilation and final output copying are excluded. This fixed-order correctness run combines native feedback and concurrency. Use Stages 362 and 363 for controlled timing. No FPGA execution or live request arrivals were measured.

Run here with Stage 353 prerequisites. Snapshot reconstruction requires Git history. The archive is included.

```bash
source ../stage34/env.sh
python snapshot.py
python tails364.py
python report.py
```
