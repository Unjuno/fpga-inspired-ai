# Stage 136 — Share a serializer across two outputs

Run `python share.py` with Stage 134 tools. Use rows 0 and 1 of the
same Stage 56 block-zero packed projection, first 16 terms. Compare
individual Stage 135 four-input piped designs with both rows driven
by a single serializer. Check all outputs on 277 back-to-back vectors
per design. The CSV label 01 denotes both rows. Three HX8K route seeds.

| Row(s) | LC | Median MHz | Results per eight clocks |
|---|---:|---:|---:|
|0|239|175.9|1|
|1|239|175.9|1|
|01|344|175.9|2|

The joint route uses 134 fewer cells (28.0%) than the sum of two
separate routes. Both rows must consume the same input vector. The
saving includes synthesis and packing changes. The independent sum is
an accounting baseline, not a co-routed pair. This test leaves fanout
at larger row counts and board-level throughput open.
