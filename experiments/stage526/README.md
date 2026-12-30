# Stage 526 — Measure the cycle cost of waiting for space

Run `python check526.py` with Stage 517 simulation tools. Replay head 116, depth 16 and Stage 522 seeds 83–98 for all three skew patterns. All 144 RTL traces passed. The Stage 516 model defaults to same-cycle reuse for earlier stages.

| Policy | Even | Late on 0 | Late on 1 |
|---|---:|---:|---:|
|Parallel|1062.5|1059.5|1056.5|
|Defer|1068.5|1062.5|1062.5|
|Both|1068.5|1062.5|1062.5|

Parallel uses the unmodified limit-three timing model. Both matches defer. Median cycles increase by 6, 3 and 6 when reuse is delayed. A full ring can still accept the next word one cycle later, subject to arbitration, credit and memory acceptance.
