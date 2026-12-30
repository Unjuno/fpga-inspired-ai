# Stage 548 — Retest reversible release at routed clocks

Run `python routed548.py` then `python report548.py`. Use Stage 536 and 547 internal frequencies, six placements, fresh seeds 123–138, Stage 534 noise and all three skew patterns. Mean estimated µs over 288 batches per tail, with equal weighting across the four tails overall.

| Policy | 320 ns | 640 ns | 960 ns | 1280 ns | Overall |
|---|---:|---:|---:|---:|---:|
|Once|9.693|10.159|12.226|14.297|11.5937|
|Wide 16|11.653|11.753|13.418|15.368|13.0478|
|Wide 64|11.590|11.698|13.472|15.519|13.0694|
|Tight 16|9.815|10.241|12.290|14.700|11.7615|
|Tight 64|9.736|10.180|12.350|14.767|11.7584|

The best reversible mean is about 1.4% slower than once. The timing model samples each deadline at the placement clock. Physical I/O and real memory traffic remain unmeasured. Each batch uses one tail duration and one skew setting. A transition within a batch could favor a different controller.
