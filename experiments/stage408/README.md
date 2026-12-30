# Stage 408 — Transferring time formats to other workloads

Run `python transfer408.py` here. Use fixed bulk, s2 and s4 calls from
Stages 397 and 398. Sort by repetition, block and profile, and keep one
history per Stage 397 workload bucket. This imposed replay order and
context definition differ from the CPU affinity traces. Use recorded wall
nanoseconds floored to microseconds before Stage 406 quantization.

| Bits / µs per count | Changes on 90 Stage 397 calls | Changes on 162 Stage 398 calls |
|---|---:|---:|
| 14 / 16 | 0 | 0 |
| 12 / 32 | 0 | 1 |
| 12 / 64 | 0 | 0 |
| 10 / 256 | 0 | 0 |
| 8 / 1024 | 0 | 14 |
| 6 / 4096 | 15 | 19 |

The 14-bit route retained the reference choices on both traces. A format
matching all Stage 406 choices (12 bits at 32 µs) changed one here.
These are historical CPU timings, with no measured FPGA execution cost.
