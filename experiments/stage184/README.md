# Stage 184 — Integrate product generation and vocabulary selection

Run `source ../stage34/env.sh && python integrated.py` with Stage 180
tools. Pulse start with the first four signed activation bytes (low byte
first). Hold each group for 16 clocks, 24 groups in order. The counter
drives the four-lane center ROM and delays the write address by three
clocks. During pipeline fill the head repeatedly writes address zero,
overwritten by the first valid product. Ignore product outputs after
entry 383. Pulse start again after done.

For seed 117 the first position of each Stage 124 document, zero and
constant ±127 inputs passed RTL simulation. All 55,296 integer scores,
their IDs, tie-broken winners and done cycles matched. Three HX8K
routes used 30 RAM blocks and 1,673 logic cells. At median 67.04 MHz,
7,977 clocks imply 119.0 µs versus Stage 180's 115.1 µs with externally
supplied products. The external payload drops from 384 × 15 to 96 × 8
distinct bits per vector if the source holds its bus between groups.
These are unconstrained timing estimates. Feature generation, activation
quantization, softmax, host transfer and physical board tests are excluded.
