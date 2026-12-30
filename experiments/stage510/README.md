# Stage 510 — Verify two local word rings against native projections

Use Stage 504 dependencies. Source `../stage34/env.sh` inside each stage directory. Run `python verify510.py`. Keep the revisable dispatcher and one folded multiplier. The high ticket bit selects the flow. Each local read pointer advances on a consumed term. Save the low nine tag bits only on fourth-word acceptance, reconstructing the flow bit at completion. Keep the selected flow through each job. Reset requires memory to flush outstanding requests.

All 72 RTL replays passed across three heads, two depths, three policies and four delay profiles at seed 41. Check memory requests, tickets, consumption timing, result cycles, tags and four signed sums. Outputs are accepted without stalls. The model checks per-flow completion order.
