# Stage 186 — Route the constrained heads

Run `source ../stage34/env.sh` with Stage 184 tools, then
`for b in 128 256 512; do python budget_route.py "$b"; done`
and `python collect_routes.py`. Use the Stage 185 hot heads for seed
117. Stage 184 checks every signed integer score, ID, winner and
completion cycle on 27 vectors per design. All passed.

| Budget | RAM | LC | Cycles | Median MHz | Estimated µs |
|---:|---:|---:|---:|---:|---:|
|128|15|1638|3336|71.75|46.5|
|256|18|1643|4232|68.95|61.4|
|512|23|1734|6024|69.25|87.0|
|Stage 184 (791 prefixes)|30|1673|7977|67.04|119.0|

Reducing program length halves block usage at 128 while logic usage
changes little. Each estimate uses three unconstrained HX8K routes
and includes on-chip product generation. Feature extraction, activation
quantization and I/O are excluded. No board measurements. The FP32
metrics in Stage 185 describe separate software evaluation.
