# 242 — Transfer delayed writes to newer text

Tokenize Stage 228–239 READMEs and Python sources at 2bb8e00 with
Stage 124's vocabulary and windowing. These 324 windows share repository
style and implementations with earlier inputs. Keep the same three
heads, 64-token prefill, 32-token greedy suffix and Stage 241 policy.
Mode −1 always returns the neural argmax. Cache diagnostics still run.

|Delay|Position matches / 31104|Prefix total|Uses|Mean distinct|Mean repeated 4-grams|
|---|---:|---:|---:|---:|---:|
|base|5043|884|0|3.54|21.97|
|0|4981|1249|27906|4.81|22.71|
|4|5096|1249|24648|5.93|20.44|
|16|5168|1249|17720|6.78|18.43|
|32|5189|1249|13781|6.94|18.05|

Immediate writes lose 62 matches to base. Prompt-only gains 146
and lowers repeated four-grams. Mean longest run still rises from
12.51 to 12.85. See Stage 243 for variation across sources.

```sh
source ../stage34/env.sh
python snapshot.py  # optional rebuild from Git
for s in 116 117 118; do python transfer.py "$s"; done
python transfer.py
```
