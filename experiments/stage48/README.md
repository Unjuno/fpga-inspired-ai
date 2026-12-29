# Stage 48 — physical FFN compaction

Run `source ../stage34/env.sh && python compact.py` under Stage 38 conditions.
Freeze the native eight-channel static policy from Stage 47 with calibration
34101. Compare dense, zeroed down columns, and narrowed packed gate/up rows
plus matching down columns. Test logits matched exactly between masked and
compact on all four archived test batches for both widths.

| Variant | Parameters | Test NLL | 1 token µs | 16 tokens µs | 96 tokens µs |
|---|---:|---:|---:|---:|---:|
|Dense|446112|4.171246|529.6|845.5|1811.3|
|Mask 48|446112|4.159672|521.4|834.1|1867.7|
|Compact 48|404640|4.159672|495.9|827.9|1712.6|
|Mask 96|446112|4.156092|518.0|823.7|1780.6|
|Compact 96|363168|4.156092|490.4|784.7|1623.3|

Full forward, batch one, fixed training prefix, no KV cache, one CPU thread,
five warmups per variant then 25 shuffled rounds of 20 calls. Median round
mean. At length 96 compact 96 reduced median time by 10.4% against dense.
Clocks uncontrolled, one CPU and checkpoint. Small NLL differences on the
reused Stage 34 test set need evaluation on separate text.
