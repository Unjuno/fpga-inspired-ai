# 244 — Gate writes separately by context length

Fill both two-way FIFO tiers on the prompt. After prefill, always shift
history and read both tiers. Only update the specified tiers. Use Stage
239 minimum and the same 64+32 greedy protocol for both snapshots.

|Writable histories|Earlier matches / 30624|Newer matches / 31104|Earlier repeated 4-grams|Newer repeated 4-grams|
|---|---:|---:|---:|---:|
|none|5873|5189|18.53|18.05|
|2|5522|4971|22.73|22.53|
|3|5653|5042|22.43|22.00|
|both|5541|4981|22.99|22.71|

Both single-tier write policies increase repetition and reduce position
matches relative to freezing both tables. The short tier alone causes
the largest match loss. Effects overlap because an emitted token changes
later lookups. Exact prefix totals stay at 1,798 and 1,249 in all arms.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python split_gate.py "$s"; done
python split_gate.py
python summary.py  # after Stage 245
```
