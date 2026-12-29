# Stage 78 — sharing overflow state across four lanes

Run `source ../stage34/env.sh && python tile.py` in Stage 77's environment.
Use four parallel signed partial sums and a common first-term bit.
Compare independent sticky flags, a single sticky OR, and 20-bit feedback
without detection. Check the mapped cells on 512 streams of 24 terms
per lane, including targeted overflows on each lane followed by a new
dot product. Check every low result and all flags at every update.

| Width | Flag policy | Packed cells | Median MHz |
|---:|---|---:|---:|
|15|Individual|211|134.39|
|15|Shared|210|120.35|
|16|Individual|211|140.33|
|16|Shared|210|126.65|
|20|None|227|152.14|

One shared flag saves one cell relative to individual flags but loses
median estimated Fmax and the identity of the affected output. At width
16 the Stage 72 native four-lane policy would replay 37136 scalar outputs
versus 9285 with individual recovery. The wide reference is faster in
this mapping. All timing values are nextpnr estimates using three seeds,
automatic IO placement and a 50 MHz target. Costs omit replay storage,
wide recovery, issue control and output reordering.
