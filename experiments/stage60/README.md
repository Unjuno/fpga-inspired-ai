# Stage 60 — pipeline cut placement after routing

Run `source ../stage34/env.sh && python pipes.py` in the Stage 59 environment.
Use the same two weight vectors, explicit signed widths, dedicated carry
allowed and the same 50 MHz placement target. Cut 0 registers products,
and cuts 1–3 register entire addition levels. Latency counts clock intervals
from the input register sampling a vector to its result at the output register.
All variants can accept one vector each clock. Check each mapped circuit
on a continuous stream of 1027 vectors, with one extra simulation index
because the simulator samples immediately before a rising edge.

| Cuts | Latency | Pack cells | Pack MHz | Down cells | Down MHz |
|---|---:|---:|---:|---:|---:|
|None|1|546|80.08|370|73.98|
|0|2|633|97.12|443|106.45|
|1|2|500|113.47|400|119.45|
|2|2|501|125.31|348|125.20|
|3|2|510|90.53|349|95.43|
|0,2|3|596|151.65|420|166.31|
|1,3|3|475|155.79|385|155.11|
|0,1,2,3|5|542|230.04|434|222.87|

Each frequency is the median of three routed nextpnr estimates. Cut 2 is
fastest among single cuts on both examples and uses fewer cells than the
uncut versions. Full pipelining raises estimated steady-state throughput
but at its median Fmax increases pack latency from 12.49 to 21.74 ns.
No clock target sweep or IO timing constraints. The uncut version uses
flat RTL here, unlike the Stage 59 wrapper. Its mapping and timing differ.
Only compare designs within this table for pipeline effects. No board data.
