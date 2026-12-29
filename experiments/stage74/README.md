# Stage 74 — burst-sensitive recovery queues

Run `source ../stage34/env.sh && python -m unittest -q && python fifo.py`
in the Stage 72 environment. Feed Stage 73 eight-lane tiles in token-major
order, one per cycle. On a flagged tile enqueue one wide replay. The
server processes one job at a time for 4 or 16 cycles. Capacity includes
the job in service. When full, a flagged tile waits for the first completion.
An unflagged tile can pass. Count drain time and reset for each layer and
domain. Compare with a seeded random permutation within each stream.
This ignores ordering buffers, release dependencies and the cost of data
retention. The primary pipeline is assumed to sustain one tile per cycle.

| Bits | Service | Policy | Capacity 4 observed / shuffled | Capacity 16 observed / shuffled |
|---:|---:|---|---:|---:|
|15|4|native|24.512% / 3.973%|11.345% / 1.313%|
|15|4|overlap|0.719% / 0.007%|0.046% / 0.001%|
|15|16|overlap|45.337% / 31.334%|32.604% / 27.393%|
|16|16|native|3.043% / 0.005%|0.742% / 0%|
|16|16|overlap|0.003% / 0%|0% / 0%|

Percent extra modeled cycles over the no-retry stream, pooling all nine
layer/domain traces. Shuffling often seriously understates backpressure.
At 15 bits with 16-cycle service, even capacity 64 leaves 28.49% extra
cycles for overlap grouping. No FPGA throughput claim. Tests compare
the event simulator with a cycle-by-cycle implementation on all 512
nine-tile patterns for 16 server configurations, plus signed overflow
detection on every three-term sequence over −9 through 9.
