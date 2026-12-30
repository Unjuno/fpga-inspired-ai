# 235 — Two distinct successors

Use the longest hit in Stage 234. Each FIFO resident stores the two most
recent distinct successors. Promote on reuse, increment its count up to 3,
and discard the older successor on insertion of a third. New counts start
at 1. Pairs occur on 1,556/30,305 and 4,041/86,925 queries per seed.

|Policy on pairs|New correct|Lost correct|Net|Accuracy|
|---|---:|---:|---:|---:|
|recent|16844|3538|13306|32.373%|
|frequent, recent on ties|16893|2258|14635|32.751%|
|alternate (older)|17001|11351|5650|30.196%|
|unique (full head on pairs)|16066|1602|14464|32.703%|
|rerank by integer score, recent on ties|16957|1758|15199|32.912%|

Reranking improves over recent on both sets (33.802% to 34.336% and
31.875% to 32.415%). Most of the gain comes from avoiding bad overrides.
See Stage 234 for denominators and Stage 239 for self-fed behavior.

Run `source ../stage34/env.sh && python dual.py` here.
