# Stage 204 — Narrow the threshold comparison

Use Stage 202 tools with `source ../stage34/env.sh`. Run
`for b in svd direct; do for m in high16 high12; do python narrow.py "$b" "$m"; done; done`
then `python narrow.py`. Keep Stage 203 setup arithmetic and score at
full precision. Compare only the high signed bits of accumulator and
negative suffix bound. Dropping equal numbers of low bits preserves
order weakly. Strict comparison can miss a rejection but cannot create
a false one. Synthesis can trim unused threshold storage.

| Bank | Bits | LC | RAM | Median MHz | Text µs | Negated µs | Rejected |
|---|---:|---:|---:|---:|---:|---:|---:|
|SVD|16|1345|16|75.75|57.13|75.19|15996|
|SVD|12|1295|15|76.15|85.61|85.67|12|
|Direct|16|1342|16|74.91|69.11|76.94|16716|
|Direct|12|1295|15|74.29|87.82|87.82|0|

All Stage 202 checks passed. Of 21,266 transactions per bank the
12-bit version rejects almost none, consuming all 6,524 clocks per
direct scan. Its time difference from full evaluation reflects route
frequency rather than useful pruning. The 16-bit comparator retains
most rejections while saving one RAM block relative to Stage 203.
Same isolated scans, timing assumptions and external inputs as Stage 202.
