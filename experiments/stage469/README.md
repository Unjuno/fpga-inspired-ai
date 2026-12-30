# Stage 469 — Clone the critical launch register

Use Stage 464 tools and frozen codes. From each directory source `../stage34/env.sh`. Run `python critical469.py`. Read the worst internal clock-to-clock path of baseline placement 1 per head. The first two launch cells correspond to activation bit 6 in lane 0 of head 116 and weight bit 1 in lane 3 of head 117. Head 118 starts at shared coded bus bit 0 and ends at a weight register. The initial operand-only lookup failed there. Extend targeting to the bus and keep its external output on the original driver.

Split LUT consumers spatially as in Stage 464. Clone that bit alone or at the same operand index in all four lanes where applicable. Check structural collapse and routed register deltas. Reuse seeds 1–3 including the selection placement. source and sink describe each routed critical path, while lane, operand and bit identify the original selection. Delay includes setup. route_ns sums only routing arcs.

Single-copy frequency improved in 3/9 pairs, median difference −4.350 MHz. Mirroring improved 2/6 with median −0.769 MHz. Physical perturbation and alternate paths limit the value of targeting just one reported launch. Stage 470 tests the multiplier itself.
