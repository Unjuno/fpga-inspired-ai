# Stage 540 — Separate the timeout decision from clock variation

Run `python common540.py` and `python ../stage537/report537.py`. Simulate the Stage 537 word patterns at a common hypothetical 100 MHz. Each of seven policies sees the same 192 cases.

| Policy | Strict | Bypass | Fixed three | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
|Mean µs|12.646|12.197|12.377|12.184|12.138|12.150|12.205|

Threshold 16 saves about 0.48% on average against bypass, with 83 wins, 40 ties and 69 losses. Its 640 ns median improves from 11.070 to 10.695 µs but its 1280 ns median rises from 14.920 to 15.045 µs. Threshold eight releases at the first possible edge in 116 cases. Its Stage 537 advantage shrinks substantially. Small workload-dependent differences do not justify a universal default. A useful next control is to arm the timer only after the first response.
