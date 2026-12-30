# Stage 201 — Pipeline the streamed signed multiplier

Run with Stage 200 tools and `source ../stage34/env.sh`, then
`for m in full1 full2 compare1 compare2; do python multiply.py "$m"; done`
and `python multiply.py`. Replay the same candidate transactions. This
time stream the aligned signed 33-bit projection and signed eight-bit
coefficient into input registers. Mode 1 multiplies and accumulates
in one stage. Mode 2 registers the 41-bit product first and delays
the threshold to match. Pay one or two fill clocks per candidate,
respectively. Stop feeding after 12 terms or done, then start the
next row after done. Speculative products in flight are ignored.
All completion cycles, reject flags and surviving scores matched
the integer reference. Both compare variants rejected the same
16,524 SVD and 18,300 direct transactions as Stage 200.

| Mode | LC | Median MHz | Text µs SVD / direct | Negated µs SVD / direct |
|---|---:|---:|---:|---:|
|Full 1|936|62.03|97.95 / 97.95|97.95 / 97.95|
|Compare 1|1027|60.55|61.39 / 73.33|84.32 / 83.00|
|Full 2|834|75.03|86.77 / 86.77|86.77 / 86.77|
|Compare 2|967|76.93|53.96 / 63.36|72.01 / 70.97|

At depth two the additional decision logic costs 133 cells. Its
estimated time per 434-row text scan drops by 37.8% for SVD and
27.0% for direct versus full at the same depth. The product register
raises frequency enough to offset its extra fill cycle in this test.
The all-zero tie still consumes 6,510 clocks at depth two with or
without pruning. These are isolated HX8K estimates from three
unconstrained routes. External projection generation, coefficient
storage and fetch, bound calculation, reduction and I/O are excluded.
