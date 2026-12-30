# 278 — Earliest certified bank rank

At W local winners per bank, rescore one rank from all 32/W low-bit
banks at a time. After rank j the maximum anchor score at local rank
j+1 bounds all omitted IDs at the anchor. Add Stage 264's independent
delta bound. Accept only when the best rescored candidate strictly
exceeds this sum. The best score cannot decrease and the cutoff cannot
increase with j. Check this nesting and all accepted scores and IDs
against dense scoring. Replace the anchor only after a failed final
test. This makes the first passing rank sufficient for evaluating
any checkpoint subset containing W.

The CSV counts attempts by first passing rank. Zero denotes failure.
Each window's initial full scan is excluded. The newer snapshot has
91,368 attempts across 92,340 positions.

|W|Newer skips|Mean candidates per position checking every rank|
|---|---:|---:|
|1|25136|31.66|
|2|29715|28.61|
|4|31069|26.09|
|8|32119|25.01|
|16|33012|24.16|
|32|33509|23.68|

W=32 recovers the global shortlist. Frequent checks have their own
cost, modeled in Stage 279. Software evaluates all ranks for validation.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python ranks.py "$s"; done
python ranks.py
```
