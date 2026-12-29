# Stage 143 — Emit one table per distinct partial sum

Run `python shared.py` with Stage 137 tools. Emit a single registered
bit plane and start signal, a signed six-bit table per distinct nonempty
group, and per-row pipelined sums with the same Stage 137 output queue.
For compact and lut here there are no duplicated groups. Compare against
share within this emitter to avoid conflating changes in RTL organization.
Check 277 vectors per design and route three HX8K seeds.

| Rows | Compact LC / MHz | Share LC / MHz | Independent lut LC / MHz |
|---|---:|---:|---:|
|4|557 / 161.6|556 / 144.6|540 / 147.1|
|8|956 / 161.6|946 / 147.3|923 / 138.4|

Greedy sharing saves ten cells over compact at eight rows but loses
23 to independent partitioning. Median estimated clock also varies.
These tests do not cover board timing or whole-network throughput.
