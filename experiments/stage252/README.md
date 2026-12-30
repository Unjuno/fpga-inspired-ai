# 252 — Bounded priority selection

After Stage 251's 6 / 2 gate, keep only the newest (n) or oldest (o)
K endpoints. Reduce these in chronological order using Stage 250's
successor rules. The n62 control retains the entire eligible mask.

|Selection|Earlier matches|Newer matches|Total prefix|Uses|Mean repeated 4-grams|
|---|---:|---:|---:|---:|---:|
|n1|3984|3844|1753|36673|13.92|
|n2|5871|5376|2978|16589|19.35|
|n3|5932|5401|2998|25525|19.31|
|n4|5932|5401|2998|25526|19.31|
|n8|5932|5401|2998|25526|19.31|
|n62|5932|5401|2998|25526|19.31|
|o1|5421|4924|2918|39390|17.54|
|o2|5811|5460|2942|23951|19.39|
|o4|5905|5401|2998|25481|19.28|

The newest single occurrence forces a singleton even on ambiguous
matches and loses 3,505 position matches versus n62. The oldest two
win on newer text but trail on earlier text. Even n3 has one fewer use
despite equal total correct. See Stage 254 for a fixed-history test.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python bounded.py "$s"; done
python bounded.py
python ../stage251/summary.py
```
