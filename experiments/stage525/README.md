# Stage 525 — Break the same-cycle ring refill path

Source `../stage34/env.sh` in each stage directory. Run `python path525.py` with Stage 523 routing tools. Rebuild head 116, sixteen words, limit three. Capture the longest internal register path using Stage 469 and check its delay against the reported frequency. Placements 4–6 reproduce the Stage 523 control. All three paths start in filled state and end at ID storage. Routing contributes 7.60–8.18 ns of 11.41–11.93 ns.

Parallel computes request valid by OR of the two eligible writers. A refused writer stays eligible because no push changes credit or consumes its space during a stall. Defer waits until the next cycle to reuse a slot freed in a full ring, removing pop and selection from the space test. Both applies the two changes together.

| Mode | Cells | Median MHz | Critical endpoints |
|---|---:|---:|---|
|Base|862|86.50|IDs in all three|
|Parallel|859|90.73|IDs in all three|
|Defer|867|109.93|IDs twice, read pointer once|
|Both|861|111.12|Read pointer, tags, filled|

The parallel rewrite alone leaves the same long path. Deferral changes scheduling and needs a new trace. Timing covers internal paths only.
