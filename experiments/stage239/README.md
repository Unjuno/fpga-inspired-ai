# 239 — Selective neural pair comparison

Stage 236 prompts and metrics. A single candidate always wins. On pairs,
rerank compares both scores, tie does so only at equal counts (else use
frequency), conflict only when the older count is higher (else use recent).
Minimum runs the full head when both counts equal one and reranks other
pairs. Fallback uses the full head for all pairs. Scores are computed for
every query for diagnostics, so this measures behavior only.

|Policy|Position matches / 30624|Total exact prefix|Mean distinct|Mean repeated 4-grams|
|---|---:|---:|---:|---:|
|rerank|5479|1786|5.14|22.15|
|tie|5447|1780|5.08|22.28|
|conflict|5351|1756|5.36|21.83|
|minimum|5541|1798|4.62|22.99|
|fallback|5509|1792|4.56|23.08|

Always reranking loses 30 position matches to fallback despite Stage
235's teacher-forced lead. Minimum gains 32 over fallback but trails
the base by 291 and repeats more 4-grams. This small exploratory margin
needs independent replication.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python ranked.py "$s"; done
python report.py
```
