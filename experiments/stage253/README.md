# 253 — Streaming prompt scan with parallel reducers

Load the 63 included prompt IDs into one block RAM. For each prediction
compare the query suffix against a sliding window of previous RAM IDs.
Each length from two to D has its own two-successor reducer. Choose the
longest length with at least two matching endpoints, falling back to
length two on a single hit. A start and 63 scan clocks give 64 clocks
per query after loading. Only the first query uses the prefill suffix
unchanged. Later queries shift the preceding reference ID.

Icarus checked both IDs, both counts and the completion cycle on 20,576
queries per depth across the two snapshots. Early simulation exposed an
undefined first done pulse. Loading now clears active and start masks
done. All depths have 6,942 hits. Two-candidate counts are 3,238, 3,072
and 2,788 for depths 2, 3 and 6. See Stage 255 for routing comparisons.
These are fixed-history lookups with no neural scoring.

```sh
source ../stage34/env.sh  # with Stage 200 RTL tools
for d in 2 3 6; do python verify_scan.py "$d"; done
python verify_scan.py
```
