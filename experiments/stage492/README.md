# Stage 492 — Preselect the next flow from opposite queue ends

Use Stage 491 tools. From each stage directory source `../stage34/env.sh`. Run `python ends492.py`. Keep the shared eight-slot quota with one slot reserved per flow. Store nine-bit payloads in one array. Flow zero starts at index zero, flow one at seven. Reconstruct the high tag bit from the selected flow. Shift only the departing flow toward its end and append at its updated length. This exposes both head descriptors without searching the queue. A separate counter tracks total occupancy.

Direct uses current occupancy and round-robin priority. Revise registers the next selection on every edge using projected occupancy after both operations. Lock selects once after issue or when the empty queue receives a job. A later arrival cannot replace that choice until service. The compacting baseline below is Stage 491 with R=1.

| Design | Cells | Median internal MHz |
|---|---:|---:|
| Compact |666|87.94|
| Direct |616|94.89|
| Revise |616|95.71|
| Lock |618|108.18|

Same head 116 and placement seeds 1–3. Area changes include the queue organization and implicit high tag bit. All nine new critical paths start on beat/address control and end on queue storage. Stage 493 checks whether early commitment changes observable behavior.
