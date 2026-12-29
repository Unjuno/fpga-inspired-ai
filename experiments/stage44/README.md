# Stage 44 — explicit sharing across LUT fabrics

Run `source ../stage34/env.sh && python fabric.py` in the Stage 43 environment.
Use exactly the 12 banks in Stage 43 raw.csv. Compare non-adjacent signed
digits against explicit sharing of odd factors followed by shifts, with
generic ABC mappings to 4- and 6-input LUTs. Each of the 48 netlists passes
the exhaustive Stage 43 byte-input check. Levels count the longest LUT
path to any output, excluding wires.

| LUT inputs | Form | Total LUTs | Mean levels | Worst levels |
|---:|---|---:|---:|---:|
|4|signed digit|3249|9.75|11|
|4|shared|3032|10.08|14|
|6|signed digit|2386|5.75|7|
|6|shared|2271|5.92|8|

Sharing reduces area counts by 6.7% and 4.8% respectively, with one
regression per fabric. Worst depth increases on both. The 4-input baseline
reproduced Stage 43's aggregate count. No physical timing inference from
unit LUT depth or cross-device area inference from counts alone.
