# Stage 407 — Pipelined decisions with delayed feedback

Run `python rtl407.py` here with Stage 403's Icarus, yowasp-yosys and
yowasp-nextpnr-ice40 environment. Input samples are already quantized.
The quantizer, execution units and job queue are outside the routed logic.

Accept a six-way context index on valid and ready. Capture its three
estimates and visit phase, then register the decision. The testbench
observes grant two sampling edges after acceptance. Grant has no downstream
stall input. The client must return exactly one later completion per grant
with matching context, arm and sample. Reset cancels outstanding work.
One busy bit per context prevents stale reads through the completion edge.
Different contexts can issue on consecutive cycles and retire out of order.

Icarus checked ready, grant, tag, arm and probe on 5,411 cycles per width.
The 1,392 grants include both Stage 406 paths and 1,200 stress jobs with
zero, full-scale and random samples. The scoreboard delayed completions
and retired 422 jobs ahead of an older outstanding one. All decisions
matched the corresponding Python precision. Each width had 3,994 input
stall cycles including waits for busy contexts.

| Bits | Sample unit in µs | HX8K logic cells | Median MHz | Minimum MHz |
|---|---:|---:|---:|---:|
| 20 | 1 | 1642 | 70.10 | 69.89 |
| 14 | 16 | 1217 | 75.99 | 74.56 |
| 8 | 1024 | 780 | 85.08 | 82.43 |

Three CT256 routes per width, automatic pins, zero RAM blocks and a
50 MHz target. At 20 bits the new protocol also changes the update path
by returning the selected arm. Comparing to Stage 403's 42.33 MHz median
cannot isolate register placement alone. These are routing estimates.
External timing, real feedback delay and board throughput remain unmeasured.
