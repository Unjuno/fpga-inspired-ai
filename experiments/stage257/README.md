# 257 — Minimum spacing between matching contexts

Stage 251 greedy protocol. Above length two require two matching prompt
endpoints separated by at least one, the context length, the context
length plus one (transition), or 16 positions. Checking the extreme
endpoints suffices. Reduce **all** occurrences of the selected length.
Length two remains eligible on one occurrence.

|Depth / spacing|Earlier / 30624|Newer / 31104|Total prefix|Uses|
|---|---:|---:|---:|---:|
|6 / 1|5932|5401|2998|25526|
|6 / context|5932|5401|2998|27132|
|6 / transition|5924|5401|2998|27189|
|6 / 16|5904|5378|2937|27273|
|32 / 1|5929|5381|2998|18504|
|32 / context|5929|5381|2998|25782|
|32 / transition|5921|5381|2998|25772|
|32 / 16|5901|5358|2937|25859|

Requiring disjoint contexts preserves both match totals while increasing
uses by 1,606 and 7,278. Requiring disjoint transitions costs eight
matches on earlier text at either depth. See Stage 258 for token equality.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python spacing.py "$s"; done
python spacing.py
python summary.py  # after Stage 259
```
