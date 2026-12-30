# 241 — Delayed write visibility

Model a FIFO holding each generated transition for D further token steps.
Queries see committed entries only. Commit in order with saved context
and current resident counts. Prefill has no delay. Discard outstanding
writes at window end. This isolates stale reads, with no physical timing
claim. Same Stage 240 inputs and minimum selector.

|D|Position matches / 30624|Uses|Changes|Mean repeated 4-grams|
|---|---:|---:|---:|---:|
|0|5541|27803|9010|22.99|
|1|5653|27356|8405|22.57|
|2|5720|26230|7883|21.77|
|4|5775|24851|7175|20.67|
|8|5852|22574|6741|19.66|
|16|5873|19172|6572|18.77|
|32|5873|15545|6364|18.53|

D=0 and D=32 reproduce normal and readonly per window. Longer delays
reduce repetition here. Matching totals at 16 and 32 coexist with
different override counts. All prefix totals remain 1,798.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python pending.py "$s"; done
python report.py
```
