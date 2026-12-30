# 261 — Stress the observed token equality

Repeat Stage 258's paired greedy comparison on 96 prompts per family
with seeds 116–118. Generate 96-token sequences with RNG seed 261.
Uniform draws IDs from zero through alphabet size minus one. Periodic
patterns use distinct IDs sampled from 0–255 with four attempted
substitutions at positions 1–53. Use the original 64/32 split.
First difference is zero-based with 32 denoting identical suffixes.

|Family|Depth|Changed suffixes / 288|Changed IDs / 9216|Correct gap 1|Correct context gap|
|---|---:|---:|---:|---:|---:|
|Uniform 2|6|24|548|996|1161|
|Uniform 2|32|33|602|642|825|
|Uniform 3|6|33|785|372|669|
|Uniform 3|32|33|785|372|669|
|Uniform 4|6|6|103|204|222|
|Uniform 4|32|6|103|204|222|
|Period 2|6|0|0|7518|7518|
|Period 2|32|126|2462|5220|7008|
|Period 3|6|0|0|7017|7017|
|Period 3|32|102|2235|4471|5960|
|Period 5|6|0|0|7553|7553|
|Period 5|32|105|2463|3705|5548|

At depth 32 the two policies disagree on 8,650 of 55,296 emitted IDs.
Stage 258's equality is corpus-dependent. Once the first token differs,
later comparisons include history divergence. Uniform suffixes are
independent of prefill and their match rates do not establish predictive
skill. All three heads reuse the same synthetic examples.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python stress.py "$s"; done
python stress.py
python summary.py
```
