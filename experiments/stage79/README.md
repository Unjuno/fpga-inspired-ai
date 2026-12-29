# Stage 79 — pipeline the shared overflow reduction

Run `source ../stage34/env.sh && python delayed.py` in the Stage 78
environment. Preserve the four arithmetic lanes and register the individual
overflow signals and first-term indication before updating the aggregate
sticky bit. The flag now refers to the previous cycle's result. Verify
all low outputs and the delayed flag on 1024 pairs of twelve-term streams
with an additional drain cycle, including isolated excursions at the last
term and at the following first term.

| Width | Direct shared MHz | Delayed MHz | Direct / delayed cells | Direct / delayed DFFs |
|---:|---:|---:|---:|---:|
|15|120.35|138.14|210 / 210|130 / 135|
|16|126.65|144.15|210 / 210|134 / 139|

Median estimated frequency rises by 14.8% and 13.8% relative to Stage 78.
The five additional registers fit without increasing packed cell count in
these runs. Both medians remain below the 20-bit baseline of 152.14 MHz.
A consumer must keep results speculative for an extra cycle. This table
excludes that buffering and the replay unit. No measured board timing.
