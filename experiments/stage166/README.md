# Stage 166 — Multiply on fill

Run `source ../stage34/env.sh && python precompute.py` with Stage 165
tools. Multiply during the 384-entry fill and store full-width results
using four RAMs. Use the same group order, integer reference and 2048
RTL checks per design. First read is group zero while the last write
commits to group 23. Sample two clocks after the final request.

| Bits | LC | Median MHz |
|---|---:|---:|
|6|335|97.8|
|8|427|90.8|
|10|555|82.8|
|12|656|77.8|

This moves multiplication off the read path but doubles RAM demand
compared with Stage 165. Only 384 scaled products are consumed per fill.
No clock gating or energy savings measured. Issue rate stays one address
per cycle and all Stage 165 integration limits apply.
