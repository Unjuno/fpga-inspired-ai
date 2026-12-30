# 269 — One temporal candidate per bank

Use Stage 264's independent delta bound on both teacher-forced snapshots
and the same three heads. Every full scan partitions 2,048 IDs into K
banks. Keep each bank's highest score (smallest ID on ties). The highest
runner-up score across banks bounds every omitted anchor ID. Accept
only on strict separation after adding the delta bound. Every accepted
ID and score matches dense scoring. A failed attempt replaces the anchor.

Low uses ID modulo K, high partitions contiguous ranges, XOR folds the
next log2(K) bits onto the low bits. Global retains the actual top K.
At K=32 over 183,255 positions including 1,929 initial full scans:

|Layout|Full scans skipped|Dense winner absent|Program words saved|
|---|---:|---:|---:|
|Global|68924|36289|29.01%|
|Low|52903|39237|20.26%|
|High|25651|77311|5.39%|
|XOR|52254|39119|19.91%|

Absent counts attempted queries where the dense winner was outside
the shortlist. The remaining failures have an inconclusive bound.
For low, 181,326 attempts include 89,186 such failures. At K=64 high
increases word count by 1.96%. Use Stage 267's program word assumptions
through Stage 273. The estimate excludes selection circuitry and timing.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python partition.py "$s"; done
python partition.py
python summary.py
```
