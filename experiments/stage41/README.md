# Stage 41 — interleaved row queues and activation broadcast

Run `source ../stage34/env.sh && python schedule.py` in the Stage 40 environment.
Freeze Stage 40 global masks for four cyclic banks. Issue one request per bank
per slot across a contiguous tile of rows. With broadcast, repeated requests for
one input address inside the tile collapse to one read. Materialize queues and
verify the summed products against dense float64 matvec on one vector per case.
432 per-layer records. No new language evaluation, same mathematical weights.

| Rows, 1/8 retained | Interleaved slots | With broadcast | Broadcast reads | Peak consumers |
|---:|---:|---:|---:|---:|
|1|11932|11932|31104|1|
|2|10745|9797|28714|2|
|4|9934|7718|24830|4|
|8|9350|5519|19181|8|
|16|8944|3487|12944|13|
|32|8668|1923|7461|21|

Reordering alone saves 27.4% of read slots at width 32 without changing
the mask. Broadcast can reduce reads below the no-reuse lower bound but
assumes unlimited simultaneous consumers and accumulator ports. A row may
receive four products per slot. These counts omit compute and routing time.
