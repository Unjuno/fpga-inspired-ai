# Stage 376 — Independent ordered KV read streams

Run `python elastic376.py` here. Repeat Stage 375 with one cursor per active
lane. Each bank accepts one head request per cycle, favoring the longest
remaining stream and breaking ties by lower lane. Preserve within-lane order
and synchronize at the end of each decode tick. Assume immediate acceptance
downstream and zero arbitration delay.

| Banks | Linear cycles | XOR | Lane |
|---:|---:|---:|---:|
| 4 | 743298 | 784097 | 680866 |
| 8 | 615060 | 590292 | 560647 |

No trace took more cycles than its synchronized counterpart. Rotation still
wins in aggregate, but four-bank XOR now loses to linear. Eight-bank rotation
is within 2.4% of the 547,601-cycle unlimited-bank total. These simulated
service counts cannot establish FPGA speedup or achievable clock rate.
