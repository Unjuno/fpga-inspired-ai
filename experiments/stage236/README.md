# 236 — Arbitration under feedback

Replay Stage 224's 319 prompts × three seeds. Prefill 64 tokens then
greedily emit 32. Update tables using emitted tokens. Global and set
selectors also learn from emissions. Freeze stops global counter updates
after prefill while retaining table writes.

|Policy|Position matches / 30624|Total exact prefix|Mean distinct|Mean repeated 4-grams|
|---|---:|---:|---:|---:|
|base (224)|5832|1471| |22.59|
|recent|4793|1484|6.26|20.50|
|alternate|4189|1202|7.69|17.95|
|unique|5509|1792|4.56|23.08|
|frequent|5346|1756|5.37|21.82|
|abstain on tier disagreement|5166|1595|4.80|22.83|
|global|4779|1481|6.27|20.49|
|set|4783|1484|6.28|20.47|
|freeze|4779|1481|6.27|20.49|

Frequent extends the prefix over recent but increases repetition. No policy
beats base on total position matches. These proxies do not measure fluency.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python compete.py "$s"; done
python report.py
```
