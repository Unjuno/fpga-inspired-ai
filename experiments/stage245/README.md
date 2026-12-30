# 245 — Direct mapping of the prompt tables

Keep both tables read-only during generation. Compare Stage 244 none
(FIFO), unlimited exact context retention (full) and one way per
address with exact key checks. Add uses the low six bits of the oldest
ID plus eight times the next ID. Numeric modes give address width B.
For each ID at offset i from oldest, XOR its left shift by s and right
shift by B−s into the address, with s = 3i mod B. Keep the low B bits.
This single fold can omit high bits. Full tag checks reject aliases.

|Layout|Earlier matches|Newer matches|Total prefix|Cache uses|Mean repeated 4-grams|
|---|---:|---:|---:|---:|---:|
|FIFO|5873|5189|3047|29326|18.29|
|full|5837|5232|3035|31432|17.63|
|add|5994|5164|2834|22159|19.99|
|5|5857|5102|2783|19549|20.91|
|6|5886|5135|2898|24422|19.91|
|7|5910|5062|2912|27348|18.94|
|8|5834|5216|2995|29679|18.33|

Add wins pooled matches but loses 25 to FIFO on newer text. At equal
64-row depth, folding increases uses and prefix length yet loses matches
on both sets. Larger folded tables reduce repetition monotonically here.
Use Stage 244 denominators. All results reuse the same three heads.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python mapping.py "$s"; done
python mapping.py
python ../stage244/summary.py
```
