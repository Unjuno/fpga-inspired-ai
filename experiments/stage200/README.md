# Stage 200 — Route a streamed early-termination lane

Use Stage 184 tools with Icarus Verilog and vvp on PATH. Run
`source ../stage34/env.sh`, then
`for m in full add compare coarse; do python lane_bench.py "$m"; done`
and `python lane_report.py`. The Python generator specializes lane.v.

Start one candidate with its signed base score minus the best outside
score, then stream 12 aligned products and bounds until done. Add tests
whether the current accumulator plus the remaining upper bound is
negative. Compare uses the negative bound supplied externally. Coarse
compares only their signed high 20 bits. Equality continues, so
truncation may delay rejection but cannot reject a possible winner.
Use score only when done and not rejected. Each transaction costs one
start cycle plus up to 12 clocks, including the decision clock on a
rejection. That clock can consume a speculative product.

For both Stage 198 banks at seed 117 test 434 candidates on the first
position of each Stage 124 document, their negations and one zero tie
(42,532 transactions per design). Check completion cycle, rejection,
and every surviving margin. Check against exhaustive integer margins
that no rejected row can tie or win. CSV cycles are totals per input
type. Report median register frequency across three unconstrained
HX8K CT256 routes and estimated µs per 434-row scan.

| Mode | LC | MHz | Text SVD / direct | Negated SVD / direct |
|---|---:|---:|---:|---:|
|Full|143|107.98|52.25 / 52.25|52.25 / 52.25|
|Add|188|107.98|30.40 / 37.10|43.26 / 42.53|
|Compare|192|105.59|31.09 / 37.94|44.24 / 43.49|
|Coarse|164|107.98|30.50 / 37.31|43.32 / 42.75|

All modes use 5,642 cycles for the tie. Coarse saves 28 cells versus
full-width compare. The input stream, bound construction, product
generation, winner reduction and host I/O are external. Unregistered
input paths are outside the register timing estimate. This is an
isolated lane with ideal delivery and no board measurements.
